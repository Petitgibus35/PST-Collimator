from picamera2 import Picamera2
import os

from newton_collimation import analyze_image


def capture_image(expoTime=12000, analogueGain=9.5):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    capture_dir = os.path.join(base_dir, "capture")
    output_dir = os.path.join(base_dir, "outputs")
    profile_path = os.path.join(base_dir, "profiles", "geometry_calibration.json")
    live_json_path = os.path.join(output_dir, "collimation.json")
    os.makedirs(capture_dir, exist_ok=True)

    width, height = 2592, 1944
    crop_x, crop_y = int(width / 2 - width / 8), int(height / 2 - height / 8)
    crop_w, crop_h = int(width / 4 + 300), int(height / 4 + 300)
    camera = Picamera2()
    config = camera.create_still_configuration(main={"size": (width, height)})
    camera.configure(config)
    camera.controls.ExposureTime = expoTime
    camera.controls.AnalogueGain = analogueGain
    camera.set_controls({"ScalerCrop": (crop_x, crop_y, crop_w, crop_h)})
    camera.start()
    image_path = os.path.join(capture_dir, "image.jpg")
    camera.capture_file(image_path)
    print("captured and saved")
    camera.stop()
    camera.close()
    print("finished")

    result = analyze_image(
        image_path=image_path,
        output_dir=output_dir,
        calibration_profile_path=profile_path,
        live_json_path=live_json_path,
    )
    print("collimation calculated")
    return result


if __name__ == "__main__":
    capture_image()
