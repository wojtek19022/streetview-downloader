import urllib
import subprocess
import os
import streetview
import asyncio
import logging
import tracemalloc
import threading
from concurrent.futures import ThreadPoolExecutor
import psutil  # To get the number of CPU cores

import pandas as pd
import numpy as np
import geopandas as gpd

from PIL import Image, UnidentifiedImageError
from matplotlib import pyplot as plt
from shapely.geometry import MultiPolygon, Point

from utils import search_files_in_dir

from constants import DATASET, OUTPUT_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
tracemalloc.start()

class StreetviewDownloader:

    def __init__(self):
        self.dataset = DATASET
        self.out_dir = OUTPUT_DIR
        self.gdf = gpd.read_file(self.dataset)
        # Calculate the number of threads to use (75% of available CPU cores)
        self.max_threads = max(1, int(psutil.cpu_count() * 0.75))

    async def main(self):
        search_locations_num = range(1, len(self.gdf))  # Define the range based on the GeoDataFrame
        await self.threaded_build_tasks(search_locations_num)

    async def download_data_by_location(self, obj):
        await asyncio.sleep(1)  # Simulate an asynchronous operation
        obj_select = self.gdf.iloc[obj]
        buffered = await self.create_projected_buffer(
            MultiPolygon([obj_select.geometry]), 
            0.0005
        )
        
        # Create a GeoDataFrame for plotting
        gdf_one = gpd.GeoDataFrame(geometry=[buffered], crs='EPSG:4326')
        points = await self.create_grid_within_multipolygon(
            buffered, 
            0.0004
        )
        
        for point in points:
            x = point.x
            y = point.y

            try:
                panos = streetview.search_panoramas(lon=x, lat=y)
            except IndexError:
                logging.error(f"Image not found for point {point}")
                continue

            if panos:
                pano_id = dict(panos[0]).get("pano_id")

                if f"{pano_id}.png" in search_files_in_dir(self.out_dir):
                    continue
                    
                try:
                    pano = streetview.get_panorama(pano_id, zoom=3)
                except UnidentifiedImageError:
                    logging.error(f"Unidentified image detected for {point}")
                    continue

                logging.info(f"Downloaded photo with ID: {pano} for object number {obj} / {len(self.gdf)}")
                photo_path = os.path.join(self.out_dir, f"{pano_id}.png")
                out_file = os.path.join(self.out_dir, "photos.csv")
                pano.save(photo_path)
                
                # ExifTool command
                command = [
                    r"D:\envirosolutions\exiftool-12.96_64\exiftool.exe",
                    f"-GPSLatitude={y}",
                    f"-GPSLatitudeRef={'N' if y >= 0 else 'S'}",
                    f"-GPSLongitude={x}",
                    f"-GPSLongitudeRef={'E' if x >= 0 else 'W'}",
                    "-overwrite_original",
                    photo_path
                ]
                
                # Run the command
                subprocess.run(command)
        
                data = {
                    "longitude": x,
                    "latitude": y, 
                    "photo_path": photo_path
                }
            
                self.create_report(data, out_file)
            else:
                logging.error(f"No photos extracted for object number {obj}")

    async def build_tasks(self, search_locations_num):
        tasks = [self.download_data_by_location(obj) for obj in search_locations_num]
        return await asyncio.gather(*tasks)

    async def threaded_build_tasks(self, search_locations_num):
        """Execute build_tasks across multiple threads with proper async integration"""
        with ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            loop = asyncio.get_event_loop()
            futures = [
                loop.run_in_executor(executor, self.run_coroutine, obj)
                for obj in search_locations_num
            ]
            results = await asyncio.gather(*futures)
            return results

    def run_coroutine(self, obj):
        """Run the coroutine in an event loop"""
        return asyncio.run(self.download_data_by_location(obj))


    async def create_projected_buffer(self, gdf_obj, distance):
        buffer = MultiPolygon([gdf_obj.buffer(distance)])
        diff = buffer.difference(gdf_obj)
        return diff

    async def create_grid_within_multipolygon(self, geom, dist):
        minx, miny, maxx, maxy = geom.bounds
        points = []
        for x in np.arange(minx, maxx, dist):
            for y in np.arange(miny, maxy, dist):
                point = Point(x, y)
                if geom.intersects(point) and len(points) <= 5:
                    points.append(point)
        return points

    def create_report(self, data, out_file):
        try:
            existing_data = pd.read_csv(out_file)
            append_mode = True
        except FileNotFoundError:
            existing_data = pd.DataFrame(columns=data.keys())
            append_mode = False

        new_data = pd.DataFrame([data])
        new_data.to_csv(out_file, mode='a', header=not append_mode, index=False)

if __name__ == "__main__":
    downloader = StreetviewDownloader()
    asyncio.run(downloader.main())
