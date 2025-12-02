person_name = input("Enter your name: ")

project_times = {}

print("\nEnter your projects and time spent on each.")
print("Type 'done' as the project name when finished.\n")

while True:
    project_name = input("Enter project name (or 'done' to finish): ")
    
    if project_name.lower() == 'done':
        break
    
    try:
        time_spent = float(input(f"Enter time spent on '{project_name}' (in hours): "))
        if time_spent < 0:
            print("Time cannot be negative. Try again.\n")
            continue

        # Accumulate time if project is entered more than once
        if project_name in project_times:
            project_times[project_name] += time_spent
        else:
            project_times[project_name] = time_spent

    except ValueError:
        print("Please enter a valid number for time.\n")

total_time = sum(project_times.values())

# Show results
if total_time == 0:
    print("\nNo time was entered. Cannot calculate percentages.")
else:
    print(f"\n{person_name}, here is the breakdown of your time spent on each project:")
    for project, time in project_times.items():
        percentage = (time / total_time) * 100
        print(f"- {project}: {time:.2f} hours ({percentage:.2f}%)")
