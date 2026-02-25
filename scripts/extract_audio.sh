#!/bin/bash

# usage: ./extract_audio.sh input_video.mp4
# outputs: input_video.mp3

INPUT="$1"

if [ -z "$INPUT" ]; then
  echo "Usage: $0 input_video_file"
  exit 1
fi

OUTPUT="${INPUT%.*}.mp3"

ffmpeg -i "$INPUT" \
  -vn \
  -acodec libmp3lame \
  -ab 192k \
  "$OUTPUT"