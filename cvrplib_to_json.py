import requests


def fetch_cvrplib_instance(instance_name):
    """
    Fetches a CVRPLIB instance from the online repository.

    Args:
        instance_name (str): Name of the instance, e.g., "A-n32-k5"

    Returns:
        str: Raw content of the .vrp file if successful, else None
    """
    url = f"http://vrp.atd-lab.inf.puc-rio.br/media/com_vrp/instances/A/{instance_name}.vrp"
    try:
        response = requests.get(url)
        response.raise_for_status()
        return response.text
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
        return None

def parse_vrp_data(raw_vrp_data):
    """
    Parses raw VRP data into structured format.

    Args:
        raw_vrp_data (str): Raw VRP file content

    Returns:
        dict: Parsed data including depot, customers, and capacity
    """
    lines = raw_vrp_data.strip().split('\n')

    # Initialize result dictionary
    parsed_data = {
        'depot': [],
        'customers': [],
        'capacity': None
    }

    # Parse metadata
    for line in lines:
        if line.startswith("CAPACITY"):
            parsed_data['capacity'] = int(line.split(":")[1].strip())
        elif line.startswith("NODE_COORD_SECTION") or line.startswith("DISPLAY_DATA_SECTION"):
            break

    # Parse customer coordinates
    coord_section = False
    demand_section = False
    demands = {}

    for line in lines:
        if line.startswith("NODE_COORD_SECTION"):
            coord_section = True
            continue
        elif line.startswith("DEMAND_SECTION"):
            coord_section = False
            demand_section = True
            continue
        elif line.startswith("DEPOT_SECTION"):
            break

        if coord_section:
            parts = line.strip().split()
            if len(parts) == 3:
                node_id = int(parts[0])
                x = float(parts[1]) / 100  # Normalize to 0-1 range
                y = float(parts[2]) / 100
                if node_id == 1:
                    parsed_data['depot'] = [x, y]
                else:
                    customer = {
                        'position': [x, y],
                        'demand': 0  # Will be filled later
                    }
                    parsed_data['customers'].append(customer)

        if demand_section:
            parts = line.strip().split()
            if len(parts) == 2:
                node_id = int(parts[0])
                if node_id != 1:
                    parsed_data['customers'][node_id - 2]['demand'] = int(parts[1])

    return parsed_data

def convert_to_custom_format(parsed_data):
    """
    Converts parsed VRP data to custom JSON format.

    Args:
        parsed_data (dict): Output from parse_vrp_data

    Returns:
        list: List containing one dataset entry in your desired format
    """
    result = [{
        'depot': parsed_data['depot'],
        'capacity': parsed_data['capacity'],
        'customers': parsed_data['customers']
    }]
    return result

def save_to_json(data, filename):
    """
    Saves data to a JSON file.

    Args:
        data (list): Data to save
        filename (str): Output file path
    """
    import json
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)

# Main Execution
if __name__ == "__main__":
    instance_name = "A-n69-k9"  # Example instance
    output_file = f"data/{instance_name}.json"

    vrp_data = fetch_cvrplib_instance(instance_name)
    if vrp_data:
        parsed_data = parse_vrp_data(vrp_data)
        formatted_data = convert_to_custom_format(parsed_data)
        save_to_json(formatted_data, output_file)
        print(f"Data saved to {output_file}")
    else:
        print(f"Failed to retrieve data for instance '{instance_name}'")
