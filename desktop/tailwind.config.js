/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        copper: {
          50: "#fdf6f2",
          100: "#f9e8dd",
          200: "#f2cdb6",
          300: "#e9ab88",
          400: "#df8156",
          500: "#d6653a",
          600: "#c84e2f",
          700: "#a63c28",
          800: "#853227",
          900: "#6c2c23",
        },
      },
    },
  },
  plugins: [],
};