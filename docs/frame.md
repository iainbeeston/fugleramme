# Frame

How the frame shows the page, and how to change it. Open the admin page at
`http://<host>.local:8080/admin` and use the **Frame** tab.

## Settings

### Panel output

Enable or disable the different outputs that are generated. The Inky Impression is automatically detected as soon as it is connected, and its image data is generated internally. The raw image data for an external e-ink panel is served via the web interface and can be enabled or disabled. Set **External panel size** to match that panel. By default it matches the Inky connected to this frame, or **13.3"** if there is none. The web view is always enabled.

### Rotation

How the frame hangs: 0° or 180° for landscape, 90° or 270° for portrait. Default is **0°**. Applies to the Inky Impression, the external e-ink panel and a web view locked to the panel. Without a panel there is nothing to turn, and therefore the option is disabled.

### Panel refresh

The shortest time the panel holds a render before newly heard birds may change it. Default is **As soon as it changes**. This is a floor and not a timer, and affects all modes. If you have a busy station, you can use this to avoid constant redraws.

### Dithering (panel only)

How the page is reduced to the six colors an e-ink panel can show. Default is **Standard**. The others are experimental: they are being compared, and may change or disappear in a later version.

- **Linear light** and **Perceptual** work from the inks' real colors and blend the dots the way the eye does. They differ in how they judge which ink is closest to a color.
- **Blue noise** uses the same colors with an even, fixed grain.
- **Linear light, fast** is a quicker, rougher way of doing **Linear light**.
- **Soft colors** gives up a little color everywhere so that the most vivid colors, which the panel cannot show, still look different from each other. **Soft highlights** does the same for tones brighter than the panel's white.
- **Vivid** keeps colors strong instead of true: a pure yellow is all yellow ink, where the options above show the closest color the inks can really make, which is paler. It lays about as much ink as **Standard** does, with the smoother dots of the experimental options.
- **Vivid, true tones** is **Vivid** with its tones as dark as they are on the page, where **Vivid** and **Standard** show mid-tones lighter. **Half vivid, half linear light** lies between the two it is named after.
- **Vivid, not darkened** leaves out the darkening and extra contrast that **Standard** and **Vivid** give the birds to make up for showing mid-tones lighter. The other options do not need it and leave it out. Those options also take all of the plates' cream out of the birds, where **Standard** and **Vivid** take out part, so a white bird comes out whiter and every bird a little cooler.

Applies to the Inky Impression and the external e-ink panel, and shows on them once you save. The preview and the web view are full color and do not show it. Without a panel there is nothing to dither for, and therefore the option is disabled.

### Test chart (panel only)

Shows a test chart on the panels in place of the page, for judging the dithering options. Default is **None**. It stays until you set it back to **None**. The web view keeps showing the page; `/frame.png` shows what the panels have.

- **Ink mixes**, **Ink bleed** and **Ink ramps** are exact patterns of dots, the same whatever **Dithering** is set to. They show how the panel's inks blend.
- **Side by side** shows the reference page four times on one panel, each through a different dithering option, so they can be compared in the same light.

Experimental, like the dithering options it is for. Without a panel there is nothing to show it on, and therefore the option is disabled.

### Resolution (web only)

The resolution of the web renders. Default is **1080p**. Independent from the e-ink panel's own size (automatically identified).

### Lock to panel (web only)

Lock the web view to the e-ink panel's shape and rotation. Default is **on** if you have an Inky Impression connected or the external e-ink panel enabled. Turn it off and pick an **Aspect** and **Portrait** to fit a TV or a desktop as well - see [Screens](screens.md). 

Without a panel there is nothing to lock to, and therefore the option is disabled.

### Margin

How much space between whats rendered and the edges, as a percentage of the short side. Default is **4%**. Raise it if your frame's passepartout covers the edges of the panel, so the birds don't end up underneath - see
[Passepartout](mounting.md#passepartout).

The single-bird modes have a wide border, so only 8% or above affects them.

While you set the margins, the panel and the web view show them in black until you save (or for 5 minutes), so you can line up your passepartout.

### Uniform (panel only)

One margin to rule them all, or one per edge. Default is **on**. Turn it off if the passepartout's window is not centred on the panel (Inky impressions are not fully centered in an A4 picture frame). Without a panel there are no edges to set, and therefore the option is disabled.
