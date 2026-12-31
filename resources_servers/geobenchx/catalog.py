# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GeoBenchX catalogs and Responses API tool schemas.

Names and argument shapes follow Solirinai/GeoBenchX commit
0edf6109ea5dca3e70fdfe081d39c9ccd0f832fb.
"""

from __future__ import annotations

from typing import Any


STATISTICAL_DATASETS = [
    "Forest area (sq. km)",
    "Forest area (% of land area)",
    "Electric power consumption (kWh per capita)",
    "Annual freshwater withdrawals, total (billion cubic meters)",
    "Annual freshwater withdrawals, total (% of internal resources)",
    "Agriculture, value added (% of GDP)",
    "GDP per capita (current US$)",
    "Labor force, total",
    "Net migration",
    "Fertility rate, births per woman",
    "Population, total",
    "Rural population, total",
    "Greenhouse gases emission, per capita, tons of carbon dioxide-equivalents ",
    "CO2 emissions per capita, tons",
    "Incidence of Tuberculosis Disease, 2023, Massachusetts Counties",
    "Incidence of Tuberculosis Disease, 2023, New York State Counties",
    "Rail lines (total route-km)",
    "Regional GDP in departments (provinces) of Peru, constant prices 2007, thousand of soles",
]

VECTOR_DATASETS = [
    "Countries",
    "Amtrak railway stations",
    "Railway lines in Bangladesh",
    "Cities and Towns of the United States, 2014",
    "Railway Network of North America",
    "Current Wildland Fire Incident Locations, size in acres",
    "Rivers in North America",
    "Lakes in North America",
    "USA counties borders",
    "USA states borders",
    "Earthquakes occurences and magnitude March 15- February 14 2025",
    "Rivers in South America",
    "Seaports of Latin America",
    "Railways in Brazil",
    "Mineral extraction facilities in Africa",
    "Power stations in Africa",
    "Railways in Africa",
    "Municipalities of Brazil",
    "Regions of Peru",
    "Provinces of Peru",
]

RASTER_DATASETS = [
    "Accumulated snow cover season 2023-2024, USA, inches",
    "Accumulated snow cover season 2024-2025, USA, inches",
    "Tibetan Plato South Asia flood extent, August 2018",
    "Bangladesh population, 2018, people, resolution 1 km",
    "USA population 2020, people, resolution 1 km",
    "Chile population, 2020, people, resolution 1 km",
    "Angola population, 2020, people, resolution 1 km",
    "Peru, Bolivia, Argentina, Chile flood, February 2018",
    "Peru population, 2018, 1 km resolution",
    "Brazil population, 2018, 1 km resolution",
    "Algeria population density per 1 km 2020, 1 km resolution",
]

COLORMAPS = [
    "Population",
    "Forest",
    "Agriculture",
    "Economics",
    "Water",
    "Hazards",
    "Environment",
    "Population divergent",
    "Forest divergent",
    "Agriculture divergent",
    "Economics divergent",
    "Water divergent",
    "Environment divergent",
    "Hazards divergent",
    "Qualitative any topic",
]

_S = {"type": "string"}
_N = {"type": "number"}
_B = {"type": "boolean"}
_A = {"type": "array", "items": {"type": "string"}}

# Each entry is name: (description, properties, required).
_SCHEMAS: dict[str, tuple[str, dict[str, Any], list[str]]] = {
    "load_data": (
        "Load a statistical dataset into a named dataframe and return its schema.",
        {"dataset": {"type": "string", "enum": STATISTICAL_DATASETS}, "output_dataframe_name": _S},
        ["dataset", "output_dataframe_name"],
    ),
    "load_geodata": (
        "Load a vector geodataset into a named geodataframe and return its schema.",
        {"geodataset": {"type": "string", "enum": VECTOR_DATASETS}, "output_geodataframe_name": _S},
        ["geodataset", "output_geodataframe_name"],
    ),
    "get_raster_path": (
        "Resolve a catalog raster to its local snapshot path.",
        {"rasterdataset": {"type": "string", "enum": RASTER_DATASETS}},
        ["rasterdataset"],
    ),
    "get_raster_description": (
        "Return raster dimensions, CRS, NoData, and summary statistics.",
        {"raster_path": _S, "output_variable_name": _S},
        ["raster_path"],
    ),
    "analyze_raster_overlap": (
        "Analyze overlap between two rasters and store statistics.",
        {
            "raster1_path": _S,
            "raster2_path": _S,
            "output_variable_name": _S,
            "resampling_method1": _S,
            "resampling_method2": _S,
            "plot_result": _B,
        },
        ["raster1_path", "raster2_path", "output_variable_name"],
    ),
    "get_values_from_raster_with_geometries": (
        "Summarize raster values masked by vector geometries.",
        {"raster_path": _S, "geodataframe_name": _S, "output_variable_name": _S, "plot_result": _B},
        ["raster_path", "geodataframe_name", "output_variable_name"],
    ),
    "merge_dataframes": (
        "Join statistical and geospatial data using named key columns.",
        {
            "dataframe_name": _S,
            "geodataframe_name": _S,
            "statkey": _S,
            "geokey": _S,
            "output_dataframe_name": _S,
        },
        ["dataframe_name", "geodataframe_name", "statkey", "geokey", "output_dataframe_name"],
    ),
    "get_unique_values": (
        "Inspect unique values in a dataframe column before filtering.",
        {"dataframe_name": _S, "column": _S},
        ["dataframe_name", "column"],
    ),
    "filter_categorical": (
        "Filter a dataframe by categorical values. filters may be a JSON object or JSON string.",
        {"dataframe_name": _S, "filters": {"type": ["object", "string"]}, "output_dataframe_name": _S},
        ["dataframe_name", "filters", "output_dataframe_name"],
    ),
    "filter_numerical": (
        "Filter a dataframe using a numerical query expression.",
        {"dataframe_name": _S, "conditions": _S, "output_dataframe_name": _S},
        ["dataframe_name", "conditions", "output_dataframe_name"],
    ),
    "calculate_column_statistics": (
        "Calculate numerical column summary statistics.",
        {
            "dataframe_name": _S,
            "column_name": _S,
            "output_variable_name": _S,
            "include_quantiles": _B,
            "additional_quantiles": {"type": ["array", "string", "null"], "items": _N},
        },
        ["dataframe_name", "column_name", "output_variable_name"],
    ),
    "create_buffer": (
        "Create metric buffers around geometries.",
        {"geodataframe_name": _S, "buffer_size": _N, "output_geodataframe_name": _S},
        ["geodataframe_name", "buffer_size", "output_geodataframe_name"],
    ),
    "make_choropleth_map": (
        "Create a choropleth map from a geodataframe column.",
        {"dataframe_name": _S, "mappingkey": _S, "legendtext": _S, "colormap": {"type": "string", "enum": COLORMAPS}},
        ["dataframe_name", "mappingkey", "legendtext", "colormap"],
    ),
    "filter_points_by_raster_values": (
        "Sample raster values at points and filter by thresholds.",
        {
            "raster_path": _S,
            "points_geodataframe_name": _S,
            "value_column": _S,
            "output_geodataframe_name": _S,
            "filter_type": {"type": "string", "enum": ["less", "greater", "between"]},
            "threshold1": _N,
            "threshold2": {"type": ["number", "null"]},
            "plot_result": _B,
        },
        [
            "raster_path",
            "points_geodataframe_name",
            "value_column",
            "output_geodataframe_name",
            "filter_type",
            "threshold1",
        ],
    ),
    "select_features_by_spatial_relationship": (
        "Select vector features satisfying any requested spatial predicate.",
        {
            "features_geodataframe_name": _S,
            "reference_geodataframe_name": _S,
            "spatial_predicates": {"type": ["array", "string"], "items": _S},
            "output_geodataframe_name": _S,
            "plot_result": _B,
        },
        [
            "features_geodataframe_name",
            "reference_geodataframe_name",
            "spatial_predicates",
            "output_geodataframe_name",
        ],
    ),
    "calculate_line_lengths": (
        "Calculate geodesically appropriate line lengths in kilometers.",
        {"geodataframe_name": _S, "output_variable_name": _S},
        ["geodataframe_name", "output_variable_name"],
    ),
    "calculate_columns": (
        "Apply arithmetic between two dataframe columns.",
        {
            "dataframe1_name": _S,
            "column1_name": _S,
            "dataframe2_name": _S,
            "column2_name": _S,
            "operation": {"type": "string", "enum": ["multiply", "divide", "add", "subtract"]},
            "output_column_name": _S,
            "output_dataframe_name": _S,
        },
        [
            "dataframe1_name",
            "column1_name",
            "dataframe2_name",
            "column2_name",
            "operation",
            "output_column_name",
            "output_dataframe_name",
        ],
    ),
    "scale_column_by_value": (
        "Apply arithmetic between a dataframe column and scalar value.",
        {
            "dataframe_name": _S,
            "column_name": _S,
            "operation": {"type": "string", "enum": ["multiply", "divide", "add", "subtract"]},
            "value": _N,
            "output_column_name": _S,
            "output_dataframe_name": _S,
        },
        ["dataframe_name", "column_name", "operation", "value", "output_column_name", "output_dataframe_name"],
    ),
    "make_heatmap": (
        "Create a density heatmap from point data.",
        {
            "geodataframe_name": _S,
            "value_column": _S,
            "center_lat": _N,
            "center_lon": _N,
            "zoom_level": _N,
            "radius": _N,
            "map_style": _S,
            "width": _N,
            "height": _N,
        },
        ["geodataframe_name", "value_column"],
    ),
    "visualize_geographies": (
        "Visualize one or more vector layers over a basemap.",
        {
            "geodataframe_names": {"type": ["array", "string"], "items": _S},
            "layer_styles": {"type": ["array", "string", "null"], "items": {"type": "object"}},
            "basemap_style": _S,
            "title": _S,
            "add_legend": _B,
        },
        ["geodataframe_names"],
    ),
    "get_centroids": (
        "Replace polygon geometries with centroids.",
        {"geodataframe_name": _S, "output_geodataframe_name": _S},
        ["geodataframe_name", "output_geodataframe_name"],
    ),
    "generate_contours_display": (
        "Generate contour lines from a raster and optionally render them.",
        {
            "raster_path": _S,
            "output_filename": _S,
            "contour_interval": _N,
            "column_title": _S,
            "nodataval": _N,
            "output_geodataframe_name": _S,
            "output_folder": _S,
            "min_value": {"type": ["number", "null"]},
            "max_value": {"type": ["number", "null"]},
            "cleanup_files": _B,
            "plot_result": _B,
            "plot_title": {"type": ["string", "null"]},
            "colormap": _S,
            "figsize": {"type": ["array", "string"], "items": _N},
            "add_colorbar": _B,
            "plot_background": _B,
        },
        [
            "raster_path",
            "output_filename",
            "contour_interval",
            "column_title",
            "nodataval",
            "output_geodataframe_name",
        ],
    ),
    "make_bivariate_map": (
        "Create a bivariate choropleth map.",
        {
            "dataframe_name": _S,
            "var1": _S,
            "var2": _S,
            "var1_name": _S,
            "var2_name": _S,
            "title": _S,
            "output_variable_name": _S,
        },
        ["dataframe_name", "var1", "var2", "var1_name", "var2_name", "title", "output_variable_name"],
    ),
    "reject_task": (
        "Reject a geospatial task that cannot be solved with the available tools and complete snapshot datasets.",
        {},
        [],
    ),
}

# Tool and argument descriptions, copied from the upstream tool definitions at the commit above:
# `description=` of each `StructuredTool.from_function(...)` and the `Annotated[type, "..."]` text of each
# argument in geobenchx/tools.py, with whitespace collapsed. They carry the limits the real tools enforce, for
# example the 150,000-feature cap of select_features_by_spatial_relationship and the 10-character column_title of
# generate_contours_display, so the model sees the same constraints in every backend. For an argument with an
# enum, upstream appends the allowed names; `_described` does the same from the enum below.

TOOL_DESCRIPTIONS = {
    "load_data": "Loads statistical data from the DATA_CATALOG into a Pandas DataFrame. Returns the DataFrame and its description, inlcuding DataFrame name, number of entries, columns names, number of non-null cells, data types, share of non-empty cells in columns.",
    "load_geodata": "Loads vector geospatial data from the GEO_CATALOG into a GeoPandas GeoDataFrame. Returns the GeoDataFrame and its description, inlcuding GeoDataFrame name, number of entries, columns names, number of non-null cells, data types, share of non-empty cells in columns.",
    "get_raster_path": "Constructs path to raster data from the catalog, handling both regular GeoTIFF and zipped files. Return path to the raster file in GEO_CATALOG, formatted for either direct GeoTIFF access or zip archive access",
    "get_raster_description": "Get description of a raster dataset including metadata (driver, width, height, number of bands, coordinate reference system, transform, nodata, data type) and basic statistics (valid pixels, min, max, mean, standard deviation, NaN count by band). Returns formatted description of raster properties and statistics",
    "analyze_raster_overlap": "Analyze overlap between two rasters (raster 1 and raster 2) and calculate statistics (total value, min, max, mean, standard deviation, count) for overlapping pixels from raster 2. Optionally displays a visualization of masked areas.",
    "get_values_from_raster_with_geometries": "Mask a raster using vector geometries from a GeoDataFrame and calculate statistics for the masked area of the raster. The tool returns statistics (total value in masked areas, min, max, mean, standard deviation, count) and stores the cropped raster data in the specified variable. Optionally displays a visualization of masked areas.",
    "merge_dataframes": "Merge statistical and geospatial dataframes using specified key columns. The resulting merged dataframe will preserve all rows from geodataset, matching with dataset where possible and filling with NaN where no match exists. Can work also on 2 DataFrame or a2 GeoDataFrames. Returns the DataFrame and its description, inlcuding DataFrame name, number of entries, columns names, number of non-null cells, data types, share of non-empty cells in columns.",
    "get_unique_values": "Gets unique values from a specified column in a DataFrame/GeoDataFrame. Should be used to clarify the spelling of names of ojects like countries, regions, subregions, continents, etc. before using the filtering tools to avoid missing objects due to using differeing spelling or convention. Returns list of unique values from a specified column in a DataFrame/GeoDataFrame.",
    "filter_categorical": "Filters DataFrame/GeoDataFrame by categorical values in specified columns. Can be used to select specific countries, subregions, continents from respective columns. To get better results, can be used after the values for filtering are compared with spellings in the selected column using get_unique_values_tool. Returns filtered DataFrame/GeoDataFrame, filters applied, details on columns and rows of the new dataframe.",
    "filter_numerical": 'Filters DataFrame/GeoDataFrame using numerical conditions via query method (e.g. "col1 > 25 and col2 < 100"). To identify most suitable values for the filter, calculate_column_statistics_tool can be used before filtering. Returns filtered DataFrame/GeoDataFrame, filters applied, details on columns and rows of the new dataframe.',
    "calculate_column_statistics": "Calculate summary statistics (count (total, valid, and missing values), min/max range, mean, standard deviation) for a numerical column in a DataFrame/GeoDataFrame. Optionally calculates quantiles (25th, 50th/median, 75th percentiles). Can calculate additional custom quantiles if specified. Returns a formatted summary of the statistics. The tool can be used before applying numerical filters to calculate the optimal filtering thresholds.",
    "create_buffer": "Create buffer zones around geometries in a GeoDataFrame using specified buffer size. Stores the result in a new GeoDataFrame with the specified name. Returns the DataFrame and its description, inlcuding DataFrame name, number of entries, columns names, number of non-null cells, data types, share of non-empty cells in columns.",
    "make_choropleth_map": "Creates a choropleth map visualization from a specified column in a GeoDataFrame.",
    "filter_points_by_raster_values": "Sample raster values at point locations and filter points based on threshold conditions. Adds these values to a specified column in the GeoDataFrame. Returns filtered GeoDataFrame. Optionally, visualizes the filtered points overlaid on the raster. Also returns text summary with filtering statistics (total points, filtered points, name of the column cotaining sampled values).",
    "select_features_by_spatial_relationship": "Select features from one GeoDataFrame based on multiple spatial relationships with another. Cannot process GeoDataFrame with over 150,000 features. Features that satisfy ANY of the specified predicates will be selected (OR logic). Automatically handles CRS differences by reprojecting features to match reference CRS. Returns flitered GeoDataFrame. Optionally, visualizes the filtered GeoDataFrame over reference GeoDataFrame. Also returns number of selected features, predicates used and name of the filtered dataframe.",
    "calculate_line_lengths": "Calculates the lengths of line features in a GeoDataFrame in kilometers, using appropriate UTM projections for accurate distance measurements. Returns total lengh of line features in km, GeoDataFrame in UTM projection with column storing features length in m, and a descritive message of the results.",
    "calculate_columns": 'Performs mathematical operations ("multiply", "divide", "add", "subtract") between columns of two DataFrames/GeoDataFrames or columns of the same DataFrame/GeoDataFrame. Returns DataFrame/GeoDataFrame with a column containing the operation result and message about operation, resulting dataframe and column.',
    "scale_column_by_value": "Performs a basic mathematical operation (multiply, divide, add, or subtract) between a column's values and a specified numeric value. It returns a new DataFrame/GeoDataFrame with the original data plus a new column containing the calculation results as well as and message about operation, resulting dataframe and column.",
    "make_heatmap": "The make_heatmap tool creates an interactive heatmap visualization from point data in a GeoDataFrame, with intensity based on values from a specified column. It returns a visualization where color intensity represents data density or magnitude, and can optionally store the HTML output. The tool supports customization of map appearance including basemap style, zoom level, and color radius.",
    "visualize_geographies": "Displays multiple GeoDataFrames as map layers with custom styling. It returns a visualization with different geometries (points, lines, polygons) rendered in distinct colors over a basemap, with optional legends and titles. The tool handles coordinate system transformations automatically and supports various basemap styles.",
    "get_centroids": "Calculates the geometric center points of polygon features in a GeoDataFrame. It returns a new GeoDataFrame that preserves all attribute columns from the original but replaces the geometry column with centroid points. Also returns description of the GeoDataFrame, inlcuding GeoDataFrame name, number of entries, columns names, number of non-null cells, data types, share of non-empty cells in columns.",
    "generate_contours_display": "Creates contour lines from raster data using GDAL's ContourGenerate algorithm. It returns a GeoDataFrame containing line geometries that represent areas of equal value with associated attributes. To get values for the function arguments, call get_raster_description_tool first. Tool supports customization of contour intervals, value ranges. Note, that common nodata values could be -99999, -9999, -32768, -999, -3.4e38 and assign function arguments accordingly. The tool also produces a shapefile that can be optionally saved, optionally can visualize background raster and generated contour lines and customize styling.",
    "make_bivariate_map": "Create and displays a bivariate choropleth map showing relationship between two variables.",
    "reject_task": "This tool should be called when the task cannot be solved to return a standardized message indicating that the current task cannot be solved with the available tools and datasets.",
}

ARGUMENT_DESCRIPTIONS = {
    "load_data": {
        "dataset": "Name of the dataset with statistical data to load. Must be one of:",
        "output_dataframe_name": "Name of the new DataFrame to create",
    },
    "load_geodata": {
        "geodataset": "Name of the geodataset with geospatial data to load. Must be one of:",
        "output_geodataframe_name": "Name of the new GeoDataFrame to create",
    },
    "get_raster_path": {
        "rasterdataset": "Name of the raster dataset to load. Must be one of:",
    },
    "get_raster_description": {
        "raster_path": "Path to the raster file",
        "output_variable_name": "Name for storing the analysis results",
    },
    "analyze_raster_overlap": {
        "raster1_path": "Path to first raster file",
        "raster2_path": "Path to second raster file",
        "output_variable_name": "Name for storing the analysis results",
        "resampling_method1": "Resampling method for first raster (max/min/sum)",
        "resampling_method2": "Resampling method for second raster (max/min/sum)",
        "plot_result": "Whether to display the result",
    },
    "get_values_from_raster_with_geometries": {
        "raster_path": "Path to the raster file to be masked and get values from",
        "geodataframe_name": "Name of GeoDataFrame with geometries in data_store",
        "output_variable_name": "Name for storing the analysis results",
        "plot_result": "Whether to display the result",
    },
    "merge_dataframes": {
        "dataframe_name": "Name of DataFrame containing statistical data",
        "geodataframe_name": "Name of GeoDataFrame containing spatial data",
        "statkey": "Column name in statistical data for joining",
        "geokey": "Column name in spatial data for joining",
        "output_dataframe_name": "Name of the merged DataFrame to create",
    },
    "get_unique_values": {
        "dataframe_name": "Name of DataFrame/GeoDataFrame to analyze",
        "column": "Column name to get unique values from",
    },
    "filter_categorical": {
        "dataframe_name": "Name of DataFrame/GeoDataFrame to filter",
        "filters": 'Dictionary of column names and values to filter by or JSON-string representation of this dictionary, for example {"Country": ["Algeria", "Angola"]}',
        "output_dataframe_name": "Name of filtered DataFrame to create",
    },
    "filter_numerical": {
        "dataframe_name": "Name of DataFrame/GeoDataFrame to filter",
        "conditions": "Query string with numerical conditions",
        "output_dataframe_name": "Name of filtered DataFrame to create",
    },
    "calculate_column_statistics": {
        "dataframe_name": "Name of DataFrame/GeoDataFrame in data_store",
        "column_name": "Name of column to analyze",
        "output_variable_name": "Name for storing the statistics results",
        "include_quantiles": "Whether to include quantiles (25th, 50th, 75th percentiles)",
        "additional_quantiles": "Optional additional quantiles to calculate (values between 0 and 1) in JSON-string representation, example, [0.95]",
    },
    "create_buffer": {
        "geodataframe_name": "Name of GeoDataFrame containing spatial data",
        "buffer_size": "Size of the buffer in meters",
        "output_geodataframe_name": "Name of the output GeoDataFrame with buffers",
    },
    "make_choropleth_map": {
        "dataframe_name": "Name of GeoDataFrame containing map data",
        "mappingkey": "Column name to visualize on map",
        "legendtext": "Title of the legend",
        "colormap": "Color scheme for the choropleth map. Must be one of:",
    },
    "filter_points_by_raster_values": {
        "raster_path": "Path to the raster file",
        "points_geodataframe_name": "Name of GeoDataFrame with points in data_store",
        "value_column": "Name of the column to store raster values",
        "output_geodataframe_name": "Name for storing the filtered GeoDataFrame",
        "filter_type": "Type of threshold filter: 'less' for < threshold1, 'greater' for > threshold1, 'between' for threshold1 <= x <= threshold2",
        "threshold1": "First threshold value",
        "threshold2": "Second threshold value (only for 'between' filter type)",
        "plot_result": "Whether to display the result",
    },
    "select_features_by_spatial_relationship": {
        "features_geodataframe_name": "Name of GeoDataFrame with features to select from",
        "reference_geodataframe_name": "Name of GeoDataFrame to select by",
        "spatial_predicates": 'List of spatial relationships between features or JSON-string representation of this list, example ["within", "touches"]',
        "output_geodataframe_name": "Name for storing the selected features",
        "plot_result": "Whether to display the result",
    },
    "calculate_line_lengths": {
        "geodataframe_name": "Name of GeoDataFrame with line features",
        "output_variable_name": "Name for storing results",
    },
    "calculate_columns": {
        "dataframe1_name": "Name of first DataFrame in data_store",
        "column1_name": "Name of column from first DataFrame",
        "dataframe2_name": "Name of second DataFrame in data_store",
        "column2_name": "Name of column from second DataFrame",
        "operation": "Mathematical operation to perform between columns",
        "output_column_name": "Name for the new column with results",
        "output_dataframe_name": "Name for storing resulting DataFrame",
    },
    "scale_column_by_value": {
        "dataframe_name": "Name of DataFrame in data_store",
        "column_name": "Name of column to scale",
        "operation": "Mathematical operation to perform",
        "value": "Numerical value for scaling",
        "output_column_name": "Name for the new column with results",
        "output_dataframe_name": "Name for storing resulting DataFrame",
    },
    "make_heatmap": {
        "geodataframe_name": "Name of GeoDataFrame containing point data",
        "value_column": "Column name for intensity values",
        "center_lat": "Center latitude for the map view",
        "center_lon": "Center longitude for the map view",
        "zoom_level": "Initial zoom level (1-20)",
        "radius": "Radius of influence for each point",
        "map_style": "Base map style to use",
        "width": "Width of the map in pixels",
        "height": "Height of the map in pixels",
    },
    "visualize_geographies": {
        "geodataframe_names": 'List of GeoDataFrame names to visualize or JSON-string representation of this list, example ["geodataframe_name_1", "geodataframe_name_2"]',
        "layer_styles": 'Optional list of style dictionaries as JSON array, each with keys: \'color\', \'alpha\', \'linewidth\', \'label\' or JSON-string representation of this list. Example: [{"color": "lightgray", "alpha": 0.5, "label": "Counties"},{"color": "blue", "alpha": 0.7, "label": "Mississippi River"}]',
        "basemap_style": "Style of the basemap",
        "title": "Title for the map",
        "add_legend": "Whether to add a legend",
    },
    "get_centroids": {
        "geodataframe_name": "Name of GeoDataFrame containing polygon geometries",
        "output_geodataframe_name": "Name for storing the GeoDataFrame with centroids",
    },
    "generate_contours_display": {
        "raster_path": "Path to the raster file",
        "output_filename": "Name for the output shapefile",
        "contour_interval": "Interval between contour lines",
        "column_title": "Name for the column containing contour values, 10 characters maximum",
        "nodataval": "Value to use for no-data pixels",
        "output_geodataframe_name": "Name for storing the resulting GeoDataFrame in state",
        "output_folder": "Folder path for storing intermediate and output files",
        "min_value": "Minimum value for contours (if None, uses raster minimum)",
        "max_value": "Maximum value for contours (if None, uses raster maximum)",
        "cleanup_files": "Whether to remove temporary files after processing",
        "plot_result": "Whether to display the plot",
        "plot_title": "Title for the plot",
        "colormap": "Matplotlib colormap name",
        "figsize": "Figure size as JSON array [width, height] in inches, e.g. '[12, 8]'",
        "add_colorbar": "Whether to add a colorbar to the plot",
        "plot_background": "Whether to display raster as background",
    },
    "make_bivariate_map": {
        "dataframe_name": "Name of GeoDataFrame containing map data",
        "var1": "Name of first variable column",
        "var2": "Name of second variable column",
        "var1_name": "Display name for first variable",
        "var2_name": "Display name for second variable",
        "title": "Title for the map",
        "output_variable_name": "Name for storing the results",
    },
    "reject_task": {},
}


def _described(tool: str, argument: str, schema: dict[str, Any]) -> dict[str, Any]:
    text = ARGUMENT_DESCRIPTIONS[tool][argument]
    if "enum" in schema:
        text += " " + ", ".join(f"'{value}'" for value in schema["enum"])
    return {**schema, "description": text}


# The argument names, types, enums and required lists are above; the wording is upstream's.
TOOL_DEFINITIONS: dict[str, tuple[str, dict[str, Any], list[str]]] = {
    name: (
        TOOL_DESCRIPTIONS[name],
        {argument: _described(name, argument, schema) for argument, schema in properties.items()},
        required,
    )
    for name, (_, properties, required) in _SCHEMAS.items()
}


def response_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": name,
            "description": description,
            "strict": False,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        }
        for name, (description, properties, required) in TOOL_DEFINITIONS.items()
    ]
