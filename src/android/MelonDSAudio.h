#ifndef MELONDSAUDIO_H
#define MELONDSAUDIO_H

#include "Configuration.h"
#include "MelonInstance.h"
#include "types.h"

namespace MelonDSAndroid
{
    extern void userEnableMic();
    extern void userDisableMic();
    extern void enableMic();
    extern void disableMic();
    extern int readMic(melonDS::s16* data, int maxlength);

    extern void setupAudio(AudioSettings audioSettings);
    extern void updateAudioSettings(AudioSettings audioSettings);
    extern void setAudioActiveInstance(std::shared_ptr<MelonInstance> instance);
    extern void cleanupAudio();
    extern void startAudio();
    extern void pauseAudio();
    extern void resetAudio();

    extern void setFastForwardSpeedState(bool enabled, float multiplier);
    extern bool isPitchSafeStretchingActive();
    extern void processEmulatorAudio(MelonInstance& instance);
    extern int readStretchedAudio(melonDS::s16* buffer, int maxFrames);
}

#endif //MELONDSAUDIO_H
