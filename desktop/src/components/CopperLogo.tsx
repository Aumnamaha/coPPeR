/**
 * Renders the coPPeR brand logo (generated from the repository `logo.png`
 * into `desktop/public/copper-logo.png`) in a crisp rounded frame. Used in
 * the top navigation bar, the compulsory base-model gate modal, the pinned
 * coPPeR base model card, and as the assistant chat avatar.
 */
interface Props {
  /** CSS pixel size (square). Defaults to 28. */
  size?: number;
  /** Extra Tailwind classes merged onto the frame. */
  className?: string;
  /** Accessible alt text. */
  alt?: string;
}

export default function CopperLogo({
  size = 28,
  className = "",
  alt = "coPPeR logo",
}: Props) {
  return (
    <img
      src="/copper-logo.png"
      alt={alt}
      width={size}
      height={size}
      draggable={false}
      className={`shrink-0 rounded-lg object-contain ring-1 ring-copper-700/60 ${className}`}
      style={{ width: size, height: size }}
    />
  );
}