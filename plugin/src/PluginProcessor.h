#pragma once
#include <JuceHeader.h>

class GuitarTranscriberProcessor : public juce::AudioProcessor
{
public:
    GuitarTranscriberProcessor();
    ~GuitarTranscriberProcessor() override = default;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override {}
    void releaseResources() override {}
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override {}

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Guitar Transcriber"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock&) override {}
    void setStateInformation(const void*, int) override {}

    // Sends transcription request to Python server on 127.0.0.1:17890.
    // Returns parsed JSON response string, empty on failure.
    juce::String requestTranscription(const juce::String& audioPath,
                                      const juce::String& outputDir);

private:
    static constexpr int kServerPort = 17890;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(GuitarTranscriberProcessor)
};
