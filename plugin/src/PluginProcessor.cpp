#include "PluginProcessor.h"
#include "PluginEditor.h"

GuitarTranscriberProcessor::GuitarTranscriberProcessor()
    : AudioProcessor(BusesProperties()
          .withInput("Input", juce::AudioChannelSet::stereo(), true)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true))
{}

juce::AudioProcessorEditor* GuitarTranscriberProcessor::createEditor()
{
    return new GuitarTranscriberEditor(*this);
}

juce::String GuitarTranscriberProcessor::requestTranscription(
    const juce::String& audioPath, const juce::String& outputDir)
{
    juce::StreamingSocket sock;
    if (!sock.connect("127.0.0.1", kServerPort, 2000))
        return {};

    juce::var request = new juce::DynamicObject();
    request.getDynamicObject()->setProperty("audio_path", audioPath);
    request.getDynamicObject()->setProperty("output_dir", outputDir);
    juce::Array<juce::var> formats;
    formats.add("midi");
    formats.add("musicxml");
    request.getDynamicObject()->setProperty("formats", formats);

    juce::String payload = juce::JSON::toString(request) + "\n";
    sock.write(payload.toRawUTF8(), (int)payload.getNumBytesAsUTF8());

    juce::MemoryBlock response;
    sock.read(&response, 4096, true);
    return juce::String(static_cast<const char*>(response.getData()),
                        response.getSize());
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new GuitarTranscriberProcessor();
}
