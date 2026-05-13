#include "PluginEditor.h"

GuitarTranscriberEditor::GuitarTranscriberEditor(GuitarTranscriberProcessor& p)
    : AudioProcessorEditor(&p), processor(p)
{
    titleLabel.setText("Guitar Transcriber", juce::dontSendNotification);
    titleLabel.setFont(juce::Font(18.0f, juce::Font::bold));
    addAndMakeVisible(titleLabel);

    fileLabel.setText("No file selected", juce::dontSendNotification);
    addAndMakeVisible(fileLabel);

    browseButton.addListener(this);
    addAndMakeVisible(browseButton);

    transcribeButton.addListener(this);
    addAndMakeVisible(transcribeButton);

    statusLabel.setText("", juce::dontSendNotification);
    addAndMakeVisible(statusLabel);

    setSize(400, 200);
}

void GuitarTranscriberEditor::paint(juce::Graphics& g)
{
    g.fillAll(getLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId));
}

void GuitarTranscriberEditor::resized()
{
    auto area = getLocalBounds().reduced(10);
    titleLabel.setBounds(area.removeFromTop(30));
    fileLabel.setBounds(area.removeFromTop(25));
    browseButton.setBounds(area.removeFromTop(30));
    area.removeFromTop(5);
    transcribeButton.setBounds(area.removeFromTop(30));
    area.removeFromTop(5);
    statusLabel.setBounds(area.removeFromTop(25));
}

void GuitarTranscriberEditor::buttonClicked(juce::Button* button)
{
    if (button == &browseButton)
    {
        auto chooser = std::make_shared<juce::FileChooser>(
            "Select audio file", juce::File{}, "*.wav;*.mp3;*.flac");
        chooser->launchAsync(juce::FileBrowserComponent::openMode |
                             juce::FileBrowserComponent::canSelectFiles,
            [this, chooser](const juce::FileChooser& fc)
            {
                auto file = fc.getResult();
                if (file.existsAsFile())
                {
                    selectedAudioPath = file.getFullPathName();
                    fileLabel.setText(file.getFileName(), juce::dontSendNotification);
                }
            });
    }
    else if (button == &transcribeButton)
    {
        if (selectedAudioPath.isEmpty())
        {
            statusLabel.setText("Select a file first.", juce::dontSendNotification);
            return;
        }
        statusLabel.setText("Transcribing...", juce::dontSendNotification);
        juce::File audioFile(selectedAudioPath);
        juce::String outputDir = audioFile.getParentDirectory().getFullPathName();
        juce::String response = processor.requestTranscription(selectedAudioPath, outputDir);
        if (response.isEmpty())
            statusLabel.setText("Error: server not running.", juce::dontSendNotification);
        else
            statusLabel.setText("Done. Check output folder.", juce::dontSendNotification);
    }
}
