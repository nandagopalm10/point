import type { Config } from "tailwindcss";
export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 950: "#0b1220", 900: "#111a2c", 800: "#18243a", 700: "#22314c", 600: "#33476b", 400: "#8da2c3", 200: "#d6e0f0" },
        accent: { 500: "#3d8bfd", 400: "#62a1ff" },
      },
    },
  },
  plugins: [],
} satisfies Config;
