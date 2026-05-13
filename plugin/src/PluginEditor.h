#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"

class GuitarTranscriberEditor : public juce::AudioProcessorEditor,
                                 public juce::Button::Listener
{
public:
    explicit GuitarTranscriberEditor(GuitarTranscriberProcessor&);
    ~GuitarTranscriberEditor() override = default;

    void paint(juce::Graphics&) override;
    void resized() override;
    void buttonClicked(juce::Button*) override;

private:
    GuitarTranscriberProcessor& processor;

    juce::Label titleLabel;
    juce::Label fileLabel;
    juce::TextButton browseButton   { "Browse Audio..." };
    juce::TextButton transcribeButton { "Transcribe" };
    juce::Label statusLabel;

    juce::String selectedAudioPath;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(GuitarTranscriberEditor)
};
