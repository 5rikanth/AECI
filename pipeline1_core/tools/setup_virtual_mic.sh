#!/usr/bin/env bash
# Creates a software microphone for automated capture tests:
#   anything played to sink "virtspk" is heard on source "virtmic".
# Used by tests/test_audio_io.py::test_record_through_virtual_mic
#   AECI_TEST_VIRTUAL_SINK=virtspk python -m pytest tests/test_audio_io.py
# Needs: pulseaudio pulseaudio-utils libasound2-plugins libportaudio2
set -e
pulseaudio --check 2>/dev/null || pulseaudio --start --exit-idle-time=-1
pactl load-module module-null-sink sink_name=virtspk sink_properties=device.description=VirtualSpeaker >/dev/null
pactl load-module module-virtual-source source_name=virtmic master=virtspk.monitor \
      source_properties=device.description=VirtualMic >/dev/null
echo "virtual mic ready: play to 'virtspk', record from 'virtmic'"
echo "(this changes your default source only if you run: pactl set-default-source virtmic)"
