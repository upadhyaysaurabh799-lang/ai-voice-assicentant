"""List current Windows audio input and output devices."""
import sounddevice as sd


def main():
    try:
        default_in, default_out = sd.default.device
    except Exception:
        default_in, default_out = None, None
    print(f"Default input: {default_in} | default output: {default_out}\n")
    print("AUDIO DEVICES")
    for index, device in enumerate(sd.query_devices()):
        inputs = int(device.get("max_input_channels", 0))
        outputs = int(device.get("max_output_channels", 0))
        if not inputs and not outputs:
            continue
        tags = []
        if inputs:
            tags.append(f"INPUT {inputs}ch")
        if outputs:
            tags.append(f"OUTPUT {outputs}ch")
        print(f"[{index}] {device['name']} | {', '.join(tags)} | "
              f"{device.get('default_samplerate', 0)} Hz | host API {device.get('hostapi')}")


if __name__ == "__main__":
    main()
