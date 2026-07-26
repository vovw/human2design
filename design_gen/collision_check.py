import os
import numpy as np
import trimesh
from trimesh.collision import CollisionManager

class CollisionCheck:
    def __init__(self, verbose=False):
        self.cm = CollisionManager()
        self.meshes = []
        self.mesh_names = {}
        self.mesh_parents = {}
        self.mesh_children = {}
        self.collide_arr = {}
        self.verbose = verbose

    def add_meshes(self, meshes, mesh_names, parent_list):
        for k, v in parent_list.items():
            mp = self.mesh_parents.setdefault(k, [])
            mp.extend(vi for vi in v if vi not in mp)
            for parent in v:
                mc = self.mesh_children.setdefault(parent, [])
                if k not in mc: mc.append(k)
        if self.verbose:
            print(f"mesh parents: {self.mesh_parents}")
            print(f"mesh children: {self.mesh_children}")

        for idx, mesh in enumerate(meshes):
            self.meshes.append(mesh)
            this_name = mesh_names[idx]
            self.mesh_names[this_name] = mesh

            hit, names = self.cm.in_collision_single(mesh, return_names=True)
            self.cm.add_object(this_name, mesh)
            if self.verbose:
                print(f"collision check for {this_name}: {hit}, {names}")

            collide_count = 0
            for name in names:
                parent_names = self.mesh_parents[this_name]
                if name in parent_names:
                    continue
                if this_name not in self.mesh_children.keys():
                    collide_count += 1
                    continue
                if name in self.mesh_children[this_name]:
                    continue
                is_parent = False
                for pname in parent_names:
                    if this_name in self.mesh_children[pname]:
                       is_parent = True
                       break
                if is_parent: continue
                collide_count += 1
            self.collide_arr[this_name] = collide_count

        if self.verbose:
            print(f"collide arr: {self.collide_arr}")
    
    def total_collisions(self):
        return sum(self.collide_arr.values())
