import { useEffect, useRef } from 'react';
import type { Raster } from '../lib/raster.ts';

/** The exact 48x48 grayscale tensor the model saw, enlarged without smoothing. */
export function InputPreview({ input, label }: { input: Raster; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = ref.current?.getContext('2d');
    if (!context) return;
    const rgba = new ImageData(input.width, input.height);
    for (let i = 0; i < input.data.length; i++) {
      const v = input.data[i];
      rgba.data.set([v, v, v, 255], i * 4);
    }
    context.putImageData(rgba, 0, 0);
  }, [input]);
  return (
    <figure className="input-preview">
      <canvas ref={ref} width={input.width} height={input.height} aria-label={label} />
      <figcaption>{label}</figcaption>
    </figure>
  );
}
