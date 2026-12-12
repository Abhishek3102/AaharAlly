import type { NextConfig } from "next";
import { withPWA } from "next-pwa";

const nextConfig: NextConfig = {
  images: {
    domains: [
      "images.unsplash.com",
      "encrypted-tbn0.gstatic.com",
      "t3.ftcdn.net",
      "png.pngtree.com",
      "www.shutterstock.com",
      "media.istockphoto.com",
      "static.vecteezy.com",
      "image.shutterstock.com",
      "img.freepik.com",
      "www.eatingwell.com",
      "watermark.lovepik.com",
      "media.gettyimages.com",
    ],
    remotePatterns: [
      {
        protocol: "https",
        hostname: "images.unsplash.com",
        port: "",
        pathname: "/**/**",
      },
      {
        protocol: "https",
        hostname: "encrypted-tbn0.gstatic.com",
        port: "",
        pathname: "/**",
      },
      {
        protocol: "https",
        hostname: "t3.ftcdn.net",
        port: "",
        pathname: "/**",
      },
      {
        protocol: "https",
        hostname: "**",
      },
    ],
  },
  // @ts-ignore
  eslint: {
    ignoreDuringBuilds: true,
  },
  typescript: {
    ignoreBuildErrors: true,
  },
  reactStrictMode: false,
};

// PWA configuration
const pwaConfig = withPWA({
  dest: "public",
  register: true,
  skipWaiting: true,
  disable: process.env.NODE_ENV === "development",
  manifest: {
    name: "AaharAlly",
    short_name: "AaharAlly",
    description: "Food Delivery App",
    start_url: "/",
    display: "standalone",
    orientation: "portrait",
    background_color: "#ffffff",
    theme_color: "#000000",
    icons: "icons",
  },
});

export default pwaConfig(nextConfig);
