def validate_neumann_faces(grid, neumann_faces):
    # Überprüfe zunächst ob nur ein einzelner String übergeben wird -> Fehler
    if isinstance(neumann_faces, str):
        raise ValueError("Die Randbezeichnungen müssen als Menge übergeben werden.")

    neumann_faces = set(neumann_faces)
    boundary_labels = {face.label for face in grid.boundary}

    unknown = neumann_faces - boundary_labels
    # unknown muss natürlich leer sein
    if unknown:
        raise ValueError(f"Unbekannte Randbezeichnungen: {unknown}")

    # Es darf nicht sein dass wir an jeder Randfläche Neumann-BC haben
    if neumann_faces == boundary_labels:
        raise ValueError(
            "Mindestens eine Seite muss eine Dirichlet-Randbedingung besitzen."
        )

    return neumann_faces
