"""
Download sample Indian traffic video for testing.

This script downloads a free sample video from Pixabay that shows
Indian road traffic suitable for testing the detection system.

Usage:
    python download_sample_video.py
"""

import os
import sys
import urllib.request

SAMPLE_VIDEOS = [
    {
        "name": "indian_traffic_sample.mp4",
        "description": "Indian intersection traffic (Pixabay free stock)",
        "url": "https://cdn.pixabay.com/video/2019/09/15/27018-361897498_large.mp4",
        "size_mb": "~15 MB",
    },
    {
        "name": "indian_highway_traffic.mp4",
        "description": "Indian highway with mixed traffic (Pixabay free stock)",
        "url": "https://cdn.pixabay.com/video/2020/06/22/42449-432890498_large.mp4",
        "size_mb": "~20 MB",
    },
]


def download_video(url: str, output_path: str, description: str = ""):
    """Download a video file with progress indicator."""
    print(f"\nDownloading: {description}")
    print(f"URL: {url}")
    print(f"Saving to: {output_path}")
    print("-" * 50)

    try:
        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, downloaded * 100 / total_size)
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                sys.stdout.write(
                    f"\r  Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)"
                )
                sys.stdout.flush()

        urllib.request.urlretrieve(url, output_path, reporthook=progress_hook)
        print(f"\n  Download complete: {output_path}")
        return True

    except Exception as e:
        print(f"\n  Download failed: {e}")
        print("  You can manually download a traffic video from:")
        print("  - https://pixabay.com/videos/search/traffic%20india/")
        print("  - https://www.pexels.com/search/videos/indian%20traffic/")
        return False


def main():
    print("=" * 60)
    print("  Traffic Management System - Sample Video Downloader")
    print("=" * 60)

    output_dir = os.path.join(os.path.dirname(__file__), "sample_data")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nOutput directory: {output_dir}")
    print(f"\nAvailable sample videos:")

    for i, video in enumerate(SAMPLE_VIDEOS, 1):
        print(f"  {i}. {video['name']} - {video['description']} ({video['size_mb']})")

    print(f"\nDownloading video 1 (recommended for testing)...")

    video = SAMPLE_VIDEOS[0]
    output_path = os.path.join(output_dir, video["name"])

    if os.path.exists(output_path):
        print(f"\n  File already exists: {output_path}")
        print("  Skipping download. Delete the file to re-download.")
    else:
        success = download_video(video["url"], output_path, video["description"])

        if success:
            print(f"\n{'=' * 60}")
            print(f"  READY TO TEST!")
            print(f"{'=' * 60}")
            print(f"\n  Process via CLI:")
            print(f"    python main.py --process {output_path}")
            print(f"\n  Or start the dashboard and upload:")
            print(f"    python main.py")
            print(f"    Open http://localhost:8000 in your browser")
            print(f"\n  You can also use your own video files.")
        else:
            print("\n  Manual download alternatives:")
            print("  1. Go to https://pixabay.com/videos/search/traffic%20india/")
            print("  2. Download any traffic video")
            print(f"  3. Save it to: {output_dir}/")
            print(f"  4. Run: python main.py --process <path_to_video>")


if __name__ == "__main__":
    main()
