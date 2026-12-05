#include "MelonDSAudio.h"
#include "MicInputOboeCallback.h"
#include "mic_blow.h"
#include "OboeCallback.h"
#include <oboe/Oboe.h>
#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>

#define MIC_BUFFER_SIZE 2048

namespace
{
// Fast-forward crackle fix (no pitch preservation): while fast-forward is
// active, the core produces audio faster than real time and its output
// buffer wraps, which the direct-read callback hears as harsh crackling.
// Instead, the emulator thread drains the core output into this queue after
// every frame and the callback reads from the queue. Excess audio is
// dropped with a short crossfade so the splice does not click either.
constexpr int kAudioChannels = 2;
constexpr int kDrainChunkFrames = 2048;
constexpr size_t kMaxBypassBufferFrames = 2880;   // 60ms at 48kHz
constexpr size_t kBypassTargetFrames = 1440;      // 30ms at 48kHz
constexpr size_t kCrossfadeFrames = 128;          // ~2.7ms at 48kHz

std::mutex bypassMutex;
std::atomic<bool> fastForwardBypassActive{false};

bool currentFastForwardEnabled = false;
float currentFastForwardMultiplier = 1.0f;

std::deque<melonDS::s16> bypassPcmQueue;

void syncBypassConfigLocked(bool soundEnabled)
{
    const bool nextActive = soundEnabled && currentFastForwardEnabled;
    if (nextActive != fastForwardBypassActive.load(std::memory_order_relaxed))
    {
        bypassPcmQueue.clear();
        fastForwardBypassActive.store(nextActive, std::memory_order_release);
    }
}

void trimBypassQueueLocked()
{
    const size_t bufferedFrames = bypassPcmQueue.size() / kAudioChannels;
    if (bufferedFrames <= kMaxBypassBufferFrames)
    {
        return;
    }

    const size_t framesToDrop = bufferedFrames - kBypassTargetFrames;
    const size_t fadeFrames = std::min({kCrossfadeFrames, framesToDrop, bufferedFrames - framesToDrop});
    if (fadeFrames > 0)
    {
        // Blend the tail of the dropped region into the head of the kept
        // region before dropping, so the splice stays click-free.
        const size_t preStart = framesToDrop - fadeFrames;
        for (size_t i = 0; i < fadeFrames; i++)
        {
            const float t = static_cast<float>(i + 1) / static_cast<float>(fadeFrames + 1);
            for (int ch = 0; ch < kAudioChannels; ch++)
            {
                const size_t dstIdx = (framesToDrop + i) * kAudioChannels + ch;
                const size_t srcIdx = (preStart + i) * kAudioChannels + ch;
                const float mixed = bypassPcmQueue[srcIdx] * (1.0f - t) + bypassPcmQueue[dstIdx] * t;
                bypassPcmQueue[dstIdx] = static_cast<melonDS::s16>(mixed);
            }
        }
    }

    bypassPcmQueue.erase(
        bypassPcmQueue.begin(),
        bypassPcmQueue.begin() + static_cast<std::ptrdiff_t>(framesToDrop * kAudioChannels)
    );
}
} // namespace

std::weak_ptr<MelonDSAndroid::MelonInstance> activeInstance;

std::shared_ptr<oboe::AudioStream> audioStream;
std::shared_ptr<OboeCallback> outputCallback;
std::shared_ptr<oboe::StabilizedCallback> stabilizedOutputCallback;

std::shared_ptr<oboe::AudioStream> micInputStream;
std::shared_ptr<MicInputOboeCallback> micInputCallback;

MelonDSAndroid::AudioSettings currentAudioSettings;
std::mutex micBufferMutex;
int actualMicSource = 0;
bool isMicInputEnabled = true;
bool isMicOn = false;
int micBufferReadPos = 0;

namespace MelonDSAndroid
{
    // AUDIO OUTPUT

    void resetAudioOutputStream();

    void setupAudioOutputStream(int audioLatency, int volume)
    {
        oboe::PerformanceMode performanceMode;
        switch (audioLatency) {
            case 0:
                performanceMode = oboe::PerformanceMode::LowLatency;
                break;
            case 1:
                performanceMode = oboe::PerformanceMode::None;
                break;
            case 2:
                performanceMode = oboe::PerformanceMode::PowerSaving;
                break;
            default:
                performanceMode = oboe::PerformanceMode::None;
        }

        outputCallback = std::make_shared<OboeCallback>(volume, resetAudioOutputStream);
        stabilizedOutputCallback = std::make_shared<oboe::StabilizedCallback>(outputCallback.get());

        outputCallback->activeInstance = activeInstance;

        oboe::AudioStreamBuilder streamBuilder;
        streamBuilder.setChannelCount(2);
        streamBuilder.setSampleRate(48000);
        streamBuilder.setFormat(oboe::AudioFormat::I16);
        streamBuilder.setFormatConversionAllowed(true);
        streamBuilder.setDirection(oboe::Direction::Output);
        streamBuilder.setPerformanceMode(performanceMode);
        streamBuilder.setSharingMode(oboe::SharingMode::Shared);
        streamBuilder.setUsage(oboe::Usage::Game);
        streamBuilder.setDataCallback(stabilizedOutputCallback);
        streamBuilder.setErrorCallback(stabilizedOutputCallback);

        oboe::Result result = streamBuilder.openStream(audioStream);
        audioStream->setPerformanceHintEnabled(true);
        audioStream->setBufferSizeInFrames(std::min(audioStream->getBufferCapacityInFrames(), 2048));
        if (result != oboe::Result::OK) {
            Log(Error, "Failed to init audio stream");
            outputCallback = nullptr;
            stabilizedOutputCallback = nullptr;
        }
    }

    void cleanupAudioOutputStream()
    {
        if (audioStream) {
            if (audioStream->getState() < oboe::StreamState::Closing) {
                audioStream->requestStop();
                audioStream->close();
            }

            audioStream = nullptr;
            outputCallback = nullptr;
            stabilizedOutputCallback = nullptr;
        }
    }

    void resetAudioOutputStream()
    {
        cleanupAudioOutputStream();
        setupAudioOutputStream(currentAudioSettings.audioLatency, currentAudioSettings.volume);
        if (audioStream) {
            audioStream->requestStart();
        }
    }

    // MICROPHONE

    void setupMicInputStream()
    {
        micInputCallback = std::make_shared<MicInputOboeCallback>(MIC_BUFFER_SIZE, micBufferMutex);
        oboe::AudioStreamBuilder micStreamBuilder;
        micStreamBuilder.setChannelCount(1);
        micStreamBuilder.setFramesPerCallback(1024);
        micStreamBuilder.setSampleRate(48000);
        micStreamBuilder.setFormat(oboe::AudioFormat::I16);
        micStreamBuilder.setFormatConversionAllowed(true);
        micStreamBuilder.setDirection(oboe::Direction::Input);
        micStreamBuilder.setInputPreset(oboe::InputPreset::VoiceRecognition);
        micStreamBuilder.setPerformanceMode(oboe::PerformanceMode::None);
        micStreamBuilder.setSharingMode(oboe::SharingMode::Exclusive);
        micStreamBuilder.setUsage(oboe::Usage::Game);
        micStreamBuilder.setDataCallback(micInputCallback);

        oboe::Result micResult = micStreamBuilder.openStream(micInputStream);
        if (micResult != oboe::Result::OK)
        {
            actualMicSource = 1;
            Log(Error, "Failed to init mic audio stream");
            micInputCallback = nullptr;
        }
    }

    void cleanupMicInputStream()
    {
        if (micInputStream)
        {
            micInputStream->requestStop();
            micInputStream->close();

            micInputStream = nullptr;

            std::lock_guard<std::mutex> lock(micBufferMutex);
            micInputCallback = nullptr;
        }
    }

    void startMicStreamIfAllowed()
    {
        if (actualMicSource == 2 && micInputStream && isMicInputEnabled && isMicOn)
            micInputStream->requestStart();
    }

    void userEnableMic()
    {
        isMicInputEnabled = true;
        startMicStreamIfAllowed();
    }

    void userDisableMic()
    {
        isMicInputEnabled = false;
        if (micInputStream)
            micInputStream->requestStop();
    }

    void enableMic()
    {
        isMicOn = true;
        startMicStreamIfAllowed();
    }

    void disableMic()
    {
        isMicOn = false;
        if (micInputStream)
            micInputStream->requestStop();
    }

    int readMic(s16* data, int maxlength)
    {
        int micSource = actualMicSource;
        if (!isMicInputEnabled)
        {
            micSource = 0;
        }

        if (micSource == 0)
        {
            memset(data, 0, maxlength * sizeof(s16));
            return maxlength;
        }

        int micBufferLength;
        s16* micBuffer;

        if (micSource == 2)
        {
            micBufferMutex.lock();
            if (!micInputCallback)
            {
                micBufferMutex.unlock();
                memset(data, 0, maxlength * sizeof(s16));
                return maxlength;
            }
            micBufferLength = MIC_BUFFER_SIZE / sizeof(s16);
            micBuffer = micInputCallback->buffer;
        }
        else
        {
            micBufferLength = sizeof(mic_blow) / sizeof(s16);
            micBuffer = (s16*) &mic_blow[0];
        }

        int readlength = 0;
        while (readlength < maxlength)
        {
            int thislen = maxlength - readlength;
            if ((micBufferReadPos + thislen) > micBufferLength)
                thislen = micBufferLength - micBufferReadPos;

            if (micSource == 2)
            {
                if (thislen > micInputCallback->bufferCount)
                    thislen = micInputCallback->bufferCount;

                micInputCallback->bufferCount -= thislen;
            }

            if (!thislen)
                break;

            memcpy(data, &micBuffer[micBufferReadPos], thislen * sizeof(s16));
            data += thislen;
            micBufferReadPos += thislen;
            if (micBufferReadPos >= micBufferLength)
                micBufferReadPos -= micBufferLength;

            readlength += thislen;
        }

        if (micSource == 2)
            micBufferMutex.unlock();

        return readlength;
    }

    // GENERAL

    void setupAudio(AudioSettings audioSettings)
    {
        isMicOn = false;
        actualMicSource = audioSettings.micSource;
        currentAudioSettings = audioSettings;

        {
            std::lock_guard<std::mutex> lock(bypassMutex);
            syncBypassConfigLocked(audioSettings.soundEnabled);
        }

        if (audioSettings.soundEnabled)
            setupAudioOutputStream(audioSettings.audioLatency, audioSettings.volume);

        if (audioSettings.micSource == 2)
            setupMicInputStream();
    }

    void updateAudioSettings(AudioSettings audioSettings)
    {
        if (audioSettings.soundEnabled && currentAudioSettings.volume > 0) {
            if (!audioStream) {
                setupAudioOutputStream(audioSettings.audioLatency, audioSettings.volume);
            } else if (currentAudioSettings.audioLatency != audioSettings.audioLatency || currentAudioSettings.volume != audioSettings.volume) {
                // Recreate audio stream with new settings
                cleanupAudioOutputStream();
                setupAudioOutputStream(audioSettings.audioLatency, audioSettings.volume);
            }
        } else if (audioStream) {
            cleanupAudioOutputStream();
        }

        int oldMicSource = actualMicSource;
        actualMicSource = audioSettings.micSource;

        if (oldMicSource == 2 && audioSettings.micSource != 2) {
            // No longer using device mic. Destroy stream
            cleanupMicInputStream();
        } else if (oldMicSource != 2 && audioSettings.micSource == 2) {
            // Now using device mic. Setup stream
            setupMicInputStream();
        }

        currentAudioSettings = audioSettings;

        std::lock_guard<std::mutex> lock(bypassMutex);
        syncBypassConfigLocked(audioSettings.soundEnabled);
    }

    void setAudioActiveInstance(std::shared_ptr<MelonInstance> instance)
    {
        activeInstance = instance;
        if (outputCallback)
            outputCallback->activeInstance = activeInstance;
    }

    void cleanupAudio()
    {
        {
            std::lock_guard<std::mutex> lock(bypassMutex);
            fastForwardBypassActive.store(false, std::memory_order_release);
            currentFastForwardEnabled = false;
            bypassPcmQueue.clear();
        }

        cleanupAudioOutputStream();
        cleanupMicInputStream();
    }

    void startAudio()
    {
        if (audioStream)
            audioStream->requestStart();

        startMicStreamIfAllowed();
    }

    void pauseAudio()
    {
        if (audioStream)
            audioStream->requestPause();

        if (micInputStream)
            micInputStream->requestStop();

        std::lock_guard<std::mutex> lock(bypassMutex);
        bypassPcmQueue.clear();
    }

    void resetAudio()
    {
        std::lock_guard<std::mutex> lock(bypassMutex);
        bypassPcmQueue.clear();
    }

    void setFastForwardSpeedState(bool enabled, float multiplier)
    {
        std::lock_guard<std::mutex> lock(bypassMutex);
        currentFastForwardEnabled = enabled;
        currentFastForwardMultiplier = multiplier;
        syncBypassConfigLocked(currentAudioSettings.soundEnabled);
    }

    bool isFastForwardBypassActive()
    {
        return fastForwardBypassActive.load(std::memory_order_acquire);
    }

    void processEmulatorAudio(MelonInstance& instance)
    {
        if (!fastForwardBypassActive.load(std::memory_order_acquire))
        {
            return;
        }

        std::lock_guard<std::mutex> lock(bypassMutex);
        if (!fastForwardBypassActive.load(std::memory_order_relaxed))
        {
            return;
        }

        // Drain everything the core has produced directly into the queue so
        // the core output buffer can never wrap and tear the waveform.
        s16 chunk[kDrainChunkFrames * kAudioChannels];
        while (true)
        {
            const int readFrames = instance.readAudioOutput(chunk, kDrainChunkFrames);
            if (readFrames <= 0)
            {
                break;
            }
            bypassPcmQueue.insert(
                bypassPcmQueue.end(),
                chunk,
                chunk + static_cast<size_t>(readFrames) * kAudioChannels
            );
            if (readFrames < kDrainChunkFrames)
            {
                break;
            }
        }

        trimBypassQueueLocked();
    }

    int readBypassAudio(s16* buffer, int maxFrames)
    {
        if (buffer == nullptr || maxFrames <= 0)
        {
            return 0;
        }

        std::lock_guard<std::mutex> lock(bypassMutex);
        if (!fastForwardBypassActive.load(std::memory_order_relaxed))
        {
            return -1;
        }

        const size_t availableFrames = bypassPcmQueue.size() / kAudioChannels;
        const size_t framesToRead = std::min(static_cast<size_t>(maxFrames), availableFrames);
        const size_t samplesToRead = framesToRead * kAudioChannels;

        for (size_t i = 0; i < samplesToRead; ++i)
        {
            buffer[i] = bypassPcmQueue.front();
            bypassPcmQueue.pop_front();
        }

        return static_cast<int>(framesToRead);
    }
}