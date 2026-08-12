from shapely.geometry import Point, shape
import geopandas as gpd
import pandas as pd
import json

def assign_to_polygons(polygons_path: str, df: pd.DataFrame) -> dict:
    """
    Assigns points to polygons based on their coordinates.
    See define_polygons.ipynb for more information.
    ----------
    params:
    * polygons_path (str): path to the GeoJSON file containing the polygons.
    * df (pd.DataFrame): DataFrame containing the points to be assigned.
    ----------
    returns:
    * region_dict (dict): dictionary containing the points assigned to each region.
    """
    with open(polygons_path, "r", encoding="utf-8") as file:
        geojson = json.load(file)
    
    geometries = []
    regions = []
    for feature in geojson['features']:
        geometries.append(shape(feature['geometry']))  
        regions.append(feature['properties']['region']) 
    
    polygons_gdf = gpd.GeoDataFrame({'region': regions, 'geometry': geometries})
    
    geometry = [Point(xy) for xy in zip(df['LONGITUDE'], df['LATITUDE'])]
    points_gdf = gpd.GeoDataFrame(df, geometry=geometry)
    
    points_gdf['region'] = None
    
    for idx, polygon_row in polygons_gdf.iterrows():
        polygon = polygon_row['geometry']
        region_name = polygon_row['region']
        points_gdf.loc[points_gdf.geometry.within(polygon), 'region'] = region_name
    
    unassigned_points = points_gdf[points_gdf['region'].isnull()]
    if not unassigned_points.empty:
        for idx, point_row in unassigned_points.iterrows():
            point = point_row['geometry']
            distances = polygons_gdf['geometry'].apply(lambda poly: poly.distance(point))
            nearest_polygon_idx = distances.idxmin()
            points_gdf.at[idx, 'region'] = polygons_gdf.at[nearest_polygon_idx, 'region']
    
    region_dict = {
        region: points_gdf[points_gdf['region'] == region].drop(columns=['region', 'geometry']).reset_index(drop=True)
        for region in regions
    }
    
    return region_dict
