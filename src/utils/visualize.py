import matplotlib.pyplot as plt


def plot_gas(gas, save_path):
    """绘制气体的 epsilon 曲线。

    Example:
        plot_gas(gas, "gas.png")
    """
    plt.figure()
    plt.plot(gas.wavelengths, [gas.epsilon[w] for w in gas.wavelengths], label=gas.name)

    plt.xlabel("Wavelength")
    plt.ylabel("Epsilon")
    plt.title("Gas Absorption Spectrum")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_light(light, save_path, label="Light"):
    """绘制光源的光强曲线。

    Example:
        plot_light(light, "light.png")
    """
    plt.figure()
    plt.plot(
        light.wavelengths, [light.intensity[w] for w in light.wavelengths], label=label
    )

    plt.xlabel("Wavelength")
    plt.ylabel("Intensity")
    plt.title("Light Spectrum")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_cell(cell, save_path):
    """绘制吸收池的入射光和出射光。

    Example:
        cell.forward()
        plot_cell(cell, "cell.png")
    """
    plt.figure()

    plt.plot(
        cell.light_in.wavelengths,
        [cell.light_in.intensity[w] for w in cell.light_in.wavelengths],
        label="Input Light",
    )

    plt.plot(
        cell.light_out.wavelengths,
        [cell.light_out.intensity[w] for w in cell.light_out.wavelengths],
        label="Output Light",
    )

    plt.xlabel("Wavelength")
    plt.ylabel("Intensity")
    plt.title("Gas Absorption")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_multiple(objects, save_path, labels=None, kind="gas"):
    """绘制多个 Gas 或 Light。

    Example:
        plot_multiple(gas_list, "gases.png")
        plot_multiple(light_list, "lights.png", kind="light")
    """
    plt.figure()

    for i, obj in enumerate(objects):
        label = labels[i] if labels else obj.name if kind == "gas" else f"Light {i + 1}"

        if kind == "gas":
            x = obj.wavelengths
            y = [obj.epsilon[w] for w in x]
        else:
            x = obj.wavelengths
            y = [obj.intensity[w] for w in x]

        plt.plot(x, y, label=label)

    plt.xlabel("Wavelength")
    plt.ylabel("Epsilon" if kind == "gas" else "Intensity")
    plt.title("Gas Absorption Spectrum" if kind == "gas" else "Light Spectrum")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
