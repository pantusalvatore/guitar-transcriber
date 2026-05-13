cmake_minimum_required(VERSION 3.22)
project(GuitarTranscriber VERSION 1.0.0)

include(FetchContent)
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG        7.0.12
)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(GuitarTranscriber
    PLUGIN_MANUFACTURER_CODE GTRX
    PLUGIN_CODE Gtr1
    FORMATS VST3 AU
    PRODUCT_NAME "Guitar Transcriber"
)

target_sources(GuitarTranscriber PRIVATE
    src/PluginProcessor.cpp
    src/PluginEditor.cpp
)

target_compile_definitions(GuitarTranscriber PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
)

target_link_libraries(GuitarTranscriber
    PRIVATE
        juce::juce_audio_utils
        juce::juce_gui_basics
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)
