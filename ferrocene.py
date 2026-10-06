import time
from rdkit import Chem
from rdkit.Chem import AllChem
import re
from rdkit.Geometry import Point3D
import numpy as np
import os
from pathlib import Path


def read_xyz(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()[2:]  # 跳过前两行
        coordinates = []
        for line in lines:
            parts = line.split()
            atom = parts[0]
            x, y, z = map(float, parts[1:])
            coordinates.append([atom, np.array([x, y, z])])
    return coordinates


def compute_rotation_matrix(vec1, vec2):
    """
    计算将 vec1 旋转到 vec2 的旋转矩阵。
    """
    # 归一化向量
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)

    # 计算旋转轴 (cross product) 和旋转角度 (dot product)
    axis = np.cross(vec1, vec2)
    angle = np.arccos(np.dot(vec1, vec2))

    if np.linalg.norm(axis) == 0:
        # 如果两个向量平行，返回单位矩阵（无旋转）
        return np.eye(3)

    axis = axis / np.linalg.norm(axis)

    # 计算旋转矩阵 (Rodrigues' rotation formula)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])

    rotation_matrix = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)

    return rotation_matrix


def rotate_and_translate(molecule, rotation_matrix, target_position, reference_position):
    """
    对分子中的所有原子应用旋转矩阵，并将分子移动到目标位置。

    参数:
    molecule: 分子坐标 (例如：[['C', [x, y, z]], ...])
    rotation_matrix: 旋转矩阵
    target_position: 分子移动的目标坐标
    reference_position: 要移动的原子初始参考坐标
    """
    rotated_molecule = []

    # 确保 reference_position 是一维数组  要移动的原子初始参考坐标
    reference_position = np.array(reference_position).reshape(-1)

    # 旋转 reference_position
    rotated_reference = np.dot(rotation_matrix, reference_position)

    # 计算平移向量
    translation_vector = target_position - rotated_reference

    # 对每个原子进行旋转和平移
    for atom, coord in molecule:
        # 确保 coord 是一维数组
        coord = np.array(coord).reshape(-1)

        # 旋转坐标
        rotated_coord = np.dot(rotation_matrix, coord)

        # 平移坐标
        translated_coord = rotated_coord + translation_vector

        rotated_molecule.append([atom, translated_coord])

    return rotated_molecule


def same_sign(num1, num2):
    if num1 > 0 and num2 > 0:
        return True
    elif num1 < 0 and num2 < 0:
        return True
    elif num1 == 0 and num2 == 0:
        return True
    else:
        return False


def mkdir(framework, dir_name, path):
    # new_name = f'{framework}-{name_PN}'
    # # dir_name = ['-'.join(map(str, row)) for row in new_name.split('-')[1:3]]
    # dir_name = new_name.split('-')[1]

    lujing = Path(path)

    xyz_path = lujing / "xyz" / framework / dir_name
    mol_path = lujing / "mol" / framework / dir_name

    xyz_path.mkdir(parents=True, exist_ok=True)
    mol_path.mkdir(parents=True, exist_ok=True)

    return xyz_path, mol_path


def convert_mol_to_xyz(mol_file, xyz_file, c_list=None, h_list=None):
    end = 0
    with open(f"{mol_file}", "r") as f:
        lines = f.readlines()
        for i in range(len(lines)):
            if 2 <= len(lines[i + 4].split()) <= 9:
                end = i + 4
                break
    if h_list:
        num_atoms = end - 4 - len(h_list)  # 获取分子中原子的数量
    else:
        num_atoms = end - 4  # 获取分子中原子的数量

    # 将mol文件头信息转换为xyz文件的头信息
    xyz_header = str(num_atoms) + "\n" + 'Eat well everyday\n'

    # 将每个原子的信息转换为xyz格式并添加到xyz文件中
    xyz_atoms = []
    for line in lines[4:end]:
        x, y, z, symbol = line.split()[:4]
        xyz_atoms.append(symbol + " " + x + " " + y + " " + z)

    if h_list:
        xyz_atoms[c_list[0]] = xyz_atoms[c_list[0]].replace('C', 'H')

        for i in c_list[1:]:
            xyz_atoms[i] = xyz_atoms[i].replace('C', 'H')
        j = 0
        for i in h_list:
            del xyz_atoms[i - j]
            j += 1

    # 将xyz头信息和每个原子的信息写入xyz文件
    with open(xyz_file, "w") as f:
        f.write(xyz_header)
        f.write("\n".join(xyz_atoms))


def xyz_to_mol(xyz_file):
    with open(xyz_file, 'r') as f:
        lines = f.readlines()

    num_atoms = int(lines[0].strip())
    atoms = []
    coords = []

    for line in lines[2:2 + num_atoms]:
        parts = line.split()
        atom_symbol = parts[0]
        x, y, z = map(float, parts[1:])
        atoms.append(atom_symbol)
        coords.append((x, y, z))

    mol = Chem.RWMol()

    for atom in atoms:
        mol.AddAtom(Chem.Atom(atom))

    conf = Chem.Conformer(len(atoms))
    for i, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(i, (x, y, z))
    mol.AddConformer(conf)

    return mol


def save_to_mol(mol, mol_file):
    Chem.MolToMolFile(mol, str(mol_file))


def connectivity_matrix_build(xyz_file_path, bond_threshold=2.6, skip_h=True, skip_cm=False):
    with open(xyz_file_path, 'r') as f:
        data = f.readlines()
        num_atoms = int(data[0])
        elements = []
        x = []
        y = []
        z = []
        for i in data[2:]:
            elements.append(i.split()[0])
            x.append(float(i.split()[1]))
            y.append(float(i.split()[2]))
            z.append(float(i.split()[3]))

    if not skip_cm:

        connectivity_matrix = np.zeros((num_atoms, num_atoms), dtype=int)

        # 计算连接矩阵
        for i in range(num_atoms):
            for j in range(i, num_atoms):
                atom_i = elements[i]
                atom_j = elements[j]

                # 计算原子之间的距离
                distance = np.sqrt(
                    (x[i] - x[j]) ** 2 +
                    (y[i] - y[j]) ** 2 +
                    (z[i] - z[j]) ** 2
                )
                if skip_h:
                    # 判断连接关系的阈值
                    if atom_i == "H" or atom_j == "H":
                        continue
                else:
                    pass

                if atom_i == "Ir" or atom_j == "Ir":
                    bond_threshold = bond_threshold
                    if distance <= bond_threshold:
                        connectivity_matrix[i, j] = 1
                        connectivity_matrix[j, i] = 1

                if atom_i == "I" or atom_j == "I":
                    bond_threshold = 2.4
                    if distance <= bond_threshold:
                        connectivity_matrix[i, j] = 1
                        connectivity_matrix[j, i] = 1
                else:
                    noir_bond_threshold = 1.9
                    if distance <= noir_bond_threshold:
                        connectivity_matrix[i, j] = 1
                        connectivity_matrix[j, i] = 1

        return connectivity_matrix, elements, x, y, z
    else:
        return elements, x, y, z


def angle_calculate(file_path, atom_idx1, atom_idx2, atom_idx3):
    # 读取 xyz 文件并提取原子坐标
    with open(file_path, 'r') as file:
        lines = file.readlines()[2:]
        atoms = []
        for line in lines:
            parts = line.split()
            atom = parts[0]
            x, y, z = map(float, parts[1:])
            atoms.append([atom, np.array([x, y, z])])

    coord1 = atoms[atom_idx1][1]  # 提取三个原子的坐标
    coord2 = atoms[atom_idx2][1]  # 第二个原子为顶点
    coord3 = atoms[atom_idx3][1]

    AB = coord2 - coord1  # 计算向量 AB 和向量 CB
    CB = coord2 - coord3

    AB_norm = np.linalg.norm(AB)  # 计算向量的模长
    CB_norm = np.linalg.norm(CB)

    dot_product = np.dot(AB, CB)  # 计算向量的点积

    cos_theta = dot_product / (AB_norm * CB_norm)  # 计算余弦值

    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # 防止浮点数误差导致 cos 值超过 [-1, 1] 的范围

    angle_rad = np.arccos(cos_theta)  # 计算角度（弧度）并转换为度数
    angle_deg = np.degrees(angle_rad)

    return angle_deg


def dihedral_angle(xyz_file_path, atom_list):
    with open(xyz_file_path, 'r') as f:
        data = f.readlines()
        x = []
        y = []
        z = []
        for i in atom_list:
            x.append(float(data[i + 2].split()[1]))
            y.append(float(data[i + 2].split()[2]))
            z.append(float(data[i + 2].split()[3]))

        x1 = np.array([x[0], y[0], z[0]], dtype=float)
        x2 = np.array([x[1], y[1], z[1]], dtype=float)
        x3 = np.array([x[2], y[2], z[2]], dtype=float)
        x4 = np.array([x[3], y[3], z[3]], dtype=float)
        f, g, h = x1 - x2, x3 - x2, x4 - x3
        a = np.cross(f, g)
        b = np.cross(h, g)
        axb = np.cross(a, b)
        cos = np.dot(a, b)
        sin = np.dot(axb, g) / np.linalg.norm(g)
        r = np.arctan2(sin, cos)
        dihedral = np.degrees(r)

        return dihedral


def traverse_molecule(atom, visited_atoms, cut_atom):
    if atom.GetIdx() in visited_atoms or atom.GetIdx() == cut_atom:
        return
    visited_atoms.append(atom.GetIdx())
    for neighbor in atom.GetNeighbors():
        if atom.GetIdx == cut_atom:
            continue
        traverse_molecule(neighbor, visited_atoms, cut_atom)


def splicing_ad(xyz_file_path, v_index_list, mol_2, connectivity_matrix):
    extra_molecule = []

    # ---- 1. 先确定每个 V 原子要删掉的 I，以及真正连接的宿主原子 ----
    i_indices_to_delete = []
    anchor_map = {}   # old_v_idx -> old_anchor_idx

    for v_idx in v_index_list:
        anchor_old = None
        for nb in mol_2.GetAtomWithIdx(v_idx).GetNeighbors():
            sym = nb.GetSymbol()
            if sym == 'I':
                i_indices_to_delete.append(nb.GetIdx())
            else:
                # V 只应有一个真正连到骨架的非 I 邻居
                anchor_old = nb.GetIdx()

        if anchor_old is None:
            raise ValueError(f"V atom {v_idx} has no non-I anchor neighbor.")
        anchor_map[v_idx] = anchor_old

    i_indices_to_delete = sorted(set(i_indices_to_delete), reverse=True)

    # ---- 2. 读 xyz 文件并把 V 标出来 ----
    with open(xyz_file_path, 'r') as f:
        lines = f.readlines()

    for v_idx in v_index_list:
        lines[v_idx + 2] = lines[v_idx + 2].replace('C', 'V', 1)

    # ---- 3. 删除那 3 个 I（只删 I，不删别的）----
    for del_idx in i_indices_to_delete:
        lines.pop(del_idx + 2)

    # 写回一次，方便后续 read_xyz
    with open(xyz_file_path, 'w') as f:
        for line in lines:
            f.write(line)

    # ---- 4. 建 old_idx -> new_idx 映射（因为删了 I）----
    def old_to_new(old_idx, deleted_old_indices):
        shift = sum(1 for d in deleted_old_indices if d < old_idx)
        return old_idx - shift

    v_index_list_new = [old_to_new(v_idx, i_indices_to_delete) for v_idx in v_index_list]
    anchor_map_new = {
        old_to_new(v_idx, i_indices_to_delete): old_to_new(anchor_map[v_idx], i_indices_to_delete)
        for v_idx in v_index_list
    }

    # ---- 5. 读取删 I 后的 xyz ----
    xyz_molecule = read_xyz(xyz_file_path)

    ad_coords = big_structrue_models['Ad']
    ad_coords = [[atom, np.array([x, y, z])] for atom, x, y, z in ad_coords]

    # Ad 模板中：3号原子是连接碳，4号原子是虚拟“指向原子”
    vector_ad = np.array(ad_coords[4][1]).reshape(-1) - np.array(ad_coords[3][1]).reshape(-1)
    reference_position = np.array(ad_coords[3][1]).reshape(-1)

    # ---- 6. 对每个 V 做拼接 ----
    for v_new in sorted(v_index_list_new, reverse=True):
        anchor_new = anchor_map_new[v_new]

        vector_xyz = xyz_molecule[anchor_new][1] - xyz_molecule[v_new][1]
        rotation_matrix = compute_rotation_matrix(vector_ad, vector_xyz)

        target_position = xyz_molecule[v_new][1]
        rotated_and_moved_ad = rotate_and_translate(
            ad_coords, rotation_matrix, target_position, reference_position
        )

        # 去掉模板中的虚拟指向原子 F
        rotated_and_moved_ad.pop(4)

        for atom_coord in rotated_and_moved_ad:
            atom, coords = atom_coord[0], np.squeeze(atom_coord[1])
            extra_molecule.append([atom, coords])

    # ---- 7. 删除所有 V 原子本身 ----
    for v_new in sorted(v_index_list_new, reverse=True):
        xyz_molecule.pop(v_new)

    final_xyz = xyz_molecule + extra_molecule

    with open(xyz_file_path, 'w') as f:
        f.write(f"{len(final_xyz)}\n")
        f.write("QwQ\n")
        for atom, coord in final_xyz:
            f.write(f"{atom} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")


# def splicing_ad(xyz_file_path, v_index_list, connectivity_matrix, element):
#     extra_molecule = []
#     del_list = []
#     v_index_list_new = []
#     with open(xyz_file_path, 'r') as mod_xyz_r:
#         mod_xyz_data = mod_xyz_r.readlines()
#     for del_atom in v_index_list:
#         for column_number, matrix_ij in enumerate(connectivity_matrix[del_atom, :]):
#             if matrix_ij == 1 and element[column_number] == 'I':
#                 del_list.append(column_number)
#     del_list = sorted(list(set(del_list) - set(v_index_list)), reverse=True)
#
#     for c_v in v_index_list:  # 重新标记几个位置原子
#         mod_xyz_data[c_v + 2] = mod_xyz_data[c_v + 2].replace('C', 'V')
#     for del_e in del_list:
#         mod_xyz_data.pop(del_e + 2)
#     for line_index, line_xyz in enumerate(mod_xyz_data):
#         if line_xyz.count('V') != 0:
#             v_index_list_new.append(line_index - 2)
#
#     with open(xyz_file_path, 'w') as mod_xyz_w:
#         for il in mod_xyz_data:
#             mod_xyz_w.write(il)
#
#     v_index_list_new = sorted(v_index_list_new, reverse=True)
#     xyz_molecule = read_xyz(xyz_file_path)
#     ad_coords = big_structrue_models['Ad']
#     ad_coords = [[atom, np.array([x, y, z])] for atom, x, y, z in ad_coords]
#     vector_ad = np.array(ad_coords[4][1:]).reshape(-1) - np.array(ad_coords[3][1:]).reshape(-1)  # Ad上的标记位置向量
#     reference_position = ad_coords[3][1:]  # 金刚烷的 4 号原子位置
#
#     for ib in v_index_list_new:
#         vector_xyz = xyz_molecule[ib - 1][1] - xyz_molecule[ib][1]  # xyz文件上的标记位置向量
#         rotation_matrix = compute_rotation_matrix(vector_ad, vector_xyz)  # 旋转矩阵
#         target_position = xyz_molecule[ib][1]  # XYZ 文件中的 ib 标记原子位置
#         rotated_and_moved_ad = rotate_and_translate(ad_coords, rotation_matrix,
#                                                     target_position, reference_position)
#         rotated_and_moved_ad.pop(4)
#         # 将原子坐标展平，并添加到 extra_molecule
#         for atom_coord in rotated_and_moved_ad:
#             atom, coords = atom_coord[0], np.squeeze(atom_coord[1])  # 使用 squeeze() 将坐标展平
#             extra_molecule.append([atom, coords])
#
#     for ic in v_index_list_new:
#         xyz_molecule.pop(ic)
#     final_xyz = xyz_molecule + extra_molecule
#
#     with open(xyz_file_path, 'w') as f:
#         f.write(f"{len(final_xyz)}\n")
#         f.write("QwQ\n")
#         for atom, coord in final_xyz:
#             f.write(f"{atom} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")


def _normalize(v):
    v = np.array(v, dtype=float).reshape(-1)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Zero-length vector encountered.")
    return v / n


def _mirror_coords(coords, axis="y"):
    """
    镜像模板以生成另一种面手性（几何对映体）。
    axis: 'x'/'y'/'z'，默认 y -> -y
    """
    ax = {"x": 0, "y": 1, "z": 2}[axis]
    out = []
    for sym, xyz in coords:
        xyz2 = np.array(xyz, dtype=float).copy()
        xyz2[ax] *= -1.0
        out.append([sym, xyz2])
    return out


def splicing_cp2fe(xyz_file_path, planar="S", mirror_axis="y"):
    c13_index_pair = []  # 通过主函数中标记过[13C]的位置来找到host原子

    xyz_molecule = read_xyz(xyz_file_path)  # 返回[[sym, np.array([x,y,z])], ...]

    for idx13, line1 in enumerate(xyz_molecule):
        if line1[0].count('[13C]') != 0:
            c13_index_pair.append(idx13)

    i1, i2 = c13_index_pair
    if i1 == i2:
        raise ValueError("Two anchor indices must be different.")
    if not (0 <= i1 < len(xyz_molecule) and 0 <= i2 < len(xyz_molecule)):
        raise IndexError("Anchor indices out of range for xyz molecule.")

    p1 = np.array(xyz_molecule[i1][1], dtype=float).reshape(-1)  # 分子host方向为[13C] -> [13C]
    p2 = np.array(xyz_molecule[i2][1], dtype=float).reshape(-1)
    v_host = _normalize(p2 - p1)

    tpl_raw = big_structrue_models["Cp2Fe"]  # 读取Cp2Fe模板坐标
    tpl_coords = [[atom, np.array([x, y, z], dtype=float)] for atom, x, y, z in tpl_raw]

    if planar.upper() == "R":  # 生成R面手性
        tpl_coords = _mirror_coords(tpl_coords, axis=mirror_axis)
    elif planar.upper() != "S":
        raise ValueError("planar must be 'S' or 'R'.")

    t1 = np.array(tpl_coords[0][1], dtype=float).reshape(-1)  # Cp2Fe模板中的C1(索引为0) -> C2(索引为1)
    t2 = np.array(tpl_coords[1][1], dtype=float).reshape(-1)
    v_tpl = _normalize(t2 - t1)

    # 第一步旋转，将Cp2Fe模板中的C1(索引为0) -> C2(索引为1)旋转到分子host方向[13C] -> [13C]
    R1 = compute_rotation_matrix(v_tpl, v_host)
    # 以Cp2Fe的 C1 为 reference，把模板整体旋转+平移到 host 的 p1
    tpl_rot = rotate_and_translate(tpl_coords, R1, target_position=p1, reference_position=t1)

    ref_host = np.array(xyz_molecule[0][1], dtype=float).reshape(-1)  # 用host上索引为0的C原子来构成参考方向，进而消除绕轴自由度
    v2_host = ref_host - p1
    v2_host = v2_host - np.dot(v2_host, v_host) * v_host  # 得到分子侧与v_host垂直的分量
    v2_host = _normalize(v2_host)

    ring_a_idx, ring_b_idx = 2, 4  # Cp2Fe上索引2和4的C原子被选中用来计算平面朝向
    qa = np.array(tpl_rot[ring_a_idx][1], dtype=float).reshape(-1)
    qb = np.array(tpl_rot[ring_b_idx][1], dtype=float).reshape(-1)
    v2_tpl = (qa - p1) + (qb - p1)
    v2_tpl = v2_tpl - np.dot(v2_tpl, v_host) * v_host  # 得到Cp2Fe侧与v_host垂直的分量
    v2_tpl = _normalize(v2_tpl)

    # 计算v2_tpl和-v2_host的平面内的夹角方向
    cross = np.cross(v2_tpl, -v2_host)
    sinang = np.dot(cross, v_host)
    cosang = np.dot(v2_tpl, -v2_host)
    angle = np.arctan2(sinang, cosang)

    # 第二次旋转，把tpl_rot绕经过p1且方向为v_host的轴旋转
    k = v_host
    K = np.array([[0, -k[2], k[1]],
                  [k[2], 0, -k[0]],
                  [-k[1], k[0], 0]], dtype=float)
    R2 = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    tpl_final = []
    for sym, coord in tpl_rot:
        c = np.array(coord, dtype=float).reshape(-1)
        c2 = (R2 @ (c - p1)) + p1
        tpl_final.append([sym, c2])

    for idx in sorted([i1, i2], reverse=True):
        xyz_molecule.pop(idx)
    final_xyz = xyz_molecule + tpl_final

    with open(xyz_file_path, "w") as f:
        f.write(f"{len(final_xyz)}\n")
        f.write(f"Cp2Fe_spliced_planar={planar}\n")
        for sym, coord in final_xyz:
            f.write(f"{sym} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")


big_structrue_models = {'Ad': [['C', 0.77764277, 1.47630617, 0.00000000],
                               ['H', 1.89742877, 1.47630617, 0.00000000],
                               ['H', 0.43135177, 2.54119017, 0.00000000],
                               ['C', 0.26098077, 0.76471017, 1.24678900],
                               ['F', 0.71902423, 1.39550666, 2.34896502],
                               ['C', 0.26068577, 0.76453417, -1.24655200],
                               ['H', 0.64125177, 1.28874917, -2.16294100],
                               ['C', 0.75042077, -0.68042883, -1.24512500],
                               ['H', 1.86994077, -0.70159683, -1.25765600],
                               ['H', 0.38392677, -1.20615583, -2.16338000],
                               ['C', 0.75076977, -0.68023983, 1.24538300],
                               ['H', 0.38456777, -1.20585983, 2.16381800],
                               ['H', 1.87029277, -0.70135983, 1.25757100],
                               ['C', 0.23383077, -1.39453083, 0.00025600],
                               ['H', 0.59464777, -2.45716983, 0.00028500],
                               ['C', -1.29172023, -1.37379083, 0.00044400],
                               ['H', -1.67852223, -1.90643283, -0.90542000],
                               ['H', -1.67825923, -1.90628883, 0.90650500],
                               ['C', -1.26460123, 0.78292517, 1.24557000],
                               ['H', -1.63138723, 1.84085617, 1.25798800],
                               ['H', -1.65083523, 0.27178017, 2.16398300],
                               ['C', -1.26490023, 0.78285017, -1.24490700],
                               ['H', -1.63159923, 1.84081817, -1.25719400],
                               ['H', -1.65144723, 0.27178317, -2.16322300],
                               ['C', -1.78382123, 0.07036817, 0.00041000],
                               ['H', -2.90595823, 0.08440817, 0.00055900]],

                        'Cp2Fe': [['C', 1.20998800, 0.00005100, 1.68204800],
                                  ['C', 0.37385800, 1.15078200, 1.68204800],
                                  ['C', 0.37395500, -1.15075100, 1.68204800],
                                  ['C', -0.97887100, -0.71125400, 1.68204800],
                                  ['C', -0.97893100, 0.71117200, 1.68204800],
                                  ['H', 0.70686600, -2.17519600, 1.65624000],
                                  ['H', -1.85030000, -1.34444200, 1.65624000],
                                  ['H', -1.85041500, 1.34428500, 1.65624000],
                                  ['Fe', 0.00000000, 0.00000000, 0.00000000],
                                  ['C', -0.37395500, -1.15075100, -1.68204800],
                                  ['C', 0.97887100, -0.71125400, -1.68204800],
                                  ['C', -1.20998800, 0.00005100, -1.68204800],
                                  ['H', -0.70686600, -2.17519600, -1.65624000],
                                  ['C', 0.97893100, 0.71117200, -1.68204800],
                                  ['H', 1.85030000, -1.34444200, -1.65624000],
                                  ['C', -0.37385800, 1.15078200, -1.68204800],
                                  ['H', -2.28716800, 0.00009700, -1.65624000],
                                  ['H', 1.85041500, 1.34428500, -1.65624000],
                                  ['H', -0.70668100, 2.17525600, -1.65624000]]}

big_structrue_smiles = {'Ad': 'C%82%83C[C@H]%84C[C@H](C[C@H](C%84)C%83)C%82'}
global Ad_num


# Ad_num = 0


def re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index):
    random_integer = np.random.randint(1, 1000000)

    AllChem.EmbedMolecule(
        mol_2,
        clearConfs=True,
        randomSeed=random_integer,
        ignoreSmoothingFailures=True,
        maxAttempts=10000,
        useRandomCoords=True,
        coordMap=coord_map)

    mol_file = mol_path / f'{new_name}.mol'
    xyz_file = xyz_path / f'{new_name}.xyz'

    Chem.MolToMolFile(mol_2, str(mol_file))

    convert_mol_to_xyz(
        mol_file,
        xyz_file,
        c_index,
        h_index)


def count_atoms_in_xyz(xyz_file_path):
    return len(read_xyz(xyz_file_path))


def clash_check_by_fragments(xyz_file_path, fragment_groups, scale=0.60, skip_h=True):
    """
    fragment_groups: list[list[int]]
        每个拼接片段在最终 xyz 中的原子索引（0-based）
    """
    vdw_radii = {
        'H': 1.20,
        'C': 1.70,
        'N': 1.55,
        'O': 1.52,
        'P': 1.80,
        'S': 1.80,
        'Fe': 2.00,
        'Ir': 2.00,
        'I': 1.98,
    }

    xyz_molecule = read_xyz(xyz_file_path)
    elements = [atom for atom, _ in xyz_molecule]
    coords = [np.array(coord, dtype=float) for _, coord in xyz_molecule]
    n_atoms = len(elements)

    fragment_atom_set = set()
    for grp in fragment_groups:
        fragment_atom_set.update(grp)

    core_indices = [i for i in range(n_atoms) if i not in fragment_atom_set]

    clash_score = 0.0
    hard_clash = False

    def check_pair(i, j):
        nonlocal clash_score, hard_clash

        sym_i = elements[i]
        sym_j = elements[j]

        if skip_h and ('H' in (sym_i, sym_j)):
            return

        d = np.linalg.norm(coords[i] - coords[j])

        # heavy-heavy 硬碰撞
        if sym_i != 'H' and sym_j != 'H' and d < 1.42:
            hard_clash = True

        ri = vdw_radii.get(sym_i, 1.70)
        rj = vdw_radii.get(sym_j, 1.70)
        cutoff = scale * (ri + rj)

        if d < cutoff:
            penalty = (cutoff - d) ** 2
            clash_score += penalty

    # fragment vs core
    for grp in fragment_groups:
        for i in grp:
            for j in core_indices:
                check_pair(i, j)

    # fragment vs fragment
    for g1 in range(len(fragment_groups)):
        for g2 in range(g1 + 1, len(fragment_groups)):
            for i in fragment_groups[g1]:
                for j in fragment_groups[g2]:
                    check_pair(i, j)

    clash_exists = hard_clash or (clash_score > 25.0)

    return clash_exists, clash_score


def splicing(framework, path, planar="S"):
    os.chdir(path)
    framework_list = ['f-phamidol', 'NNP']
    if framework_list.count(framework) == 0:
        print(f'The framwork is not supported, Supported frameworks are {framework_list}')
        exit()
    if framework == 'f-phamidol':

        with open('f-phamidol_M5.txt', 'r') as Fphamidol_M5:
            Fphamidol_M5_smlies_and_Name = Fphamidol_M5.readlines()
            for lineM5 in Fphamidol_M5_smlies_and_Name:
                if lineM5 == '\n':
                    Fphamidol_M5_smlies_and_Name.remove(lineM5)

        with open('f-phamidol_M2.txt', 'r') as Fphamidol_M2:
            Fphamidol_M2_smlies_and_Name = Fphamidol_M2.readlines()
            for lineM2 in Fphamidol_M2_smlies_and_Name:
                if lineM2 == '\n':
                    Fphamidol_M2_smlies_and_Name.remove(lineM2)

        with open('f-phamidol_M1.txt', 'r') as Fphamidol_M1:
            Fphamidol_M1_smlies_and_Name = Fphamidol_M1.readlines()
            for lineM1 in Fphamidol_M1_smlies_and_Name:
                if lineM1 == '\n':
                    Fphamidol_M1_smlies_and_Name.remove(lineM1)

        for line_M5 in Fphamidol_M5_smlies_and_Name:  # M5 layer
            Fphamidol_M5_smlies = line_M5.split()[0]
            name_M5 = line_M5.split()[1]

            global Ad_num
            Ad_num = 0

            ### for Ad ###
            if Fphamidol_M5_smlies.count('[Ad]') != 0:
                # spiro_4atom_sp3_P_smlies = spiro_4atom_sp3_P_smlies.replace('[Ad]', '[V](C)(C)C')
                Fphamidol_M5_smlies = Fphamidol_M5_smlies.replace('[Ad]', '[V](I)(I)I')
                Ad_num += 1
            ### for Ad ###

            with open('f-phamidol_final_smiles.txt', 'a') as f:
                f.write(f'\n{name_M5}\n')

            if Fphamidol_M5_smlies.count('CC(O[C@@H]') == 0:
                SMILES = '[C@@H]1([He])[13C]=[13C][P+]([Kr])([Kr])[S+]23([H])([H])[N+]1([Ce])CC(=O)N2C([Ne])C[OH+]3'
                # testing Ir and S+
            else:
                SMILES = '[C@H]1([He])[13C]=[13C][P+]([Kr])([Kr])[S+]23([H])([H])[N+]1([Ce])CC(=O)N2C([Ne])C[OH+]3'
                # testing Ir and S+

            Fphamidol_M5_smlies = Fphamidol_M5_smlies[Fphamidol_M5_smlies.index('['):]

            left_bracket_num = 0
            right_bracket_num = 0
            he_end_num = 0
            for idx, he_i in enumerate(Fphamidol_M5_smlies):
                if he_i == '(':
                    left_bracket_num += 1
                if he_i == ')':
                    right_bracket_num += 1
                if left_bracket_num != 0 and right_bracket_num != 0 and right_bracket_num == left_bracket_num:
                    he_end_num = idx
                    break

            smiles_he = Fphamidol_M5_smlies[Fphamidol_M5_smlies.index('(') + 1:he_end_num]

            Fphamidol_M5_smlies = Fphamidol_M5_smlies[Fphamidol_M5_smlies.index('P'):]

            left_bracket_num = 0
            right_bracket_num = 0
            Ar1_end_num = 0
            for idx, kr_i in enumerate(Fphamidol_M5_smlies):
                if kr_i == '(':
                    left_bracket_num += 1
                if kr_i == ')':
                    right_bracket_num += 1
                if left_bracket_num != 0 and right_bracket_num != 0 and left_bracket_num == right_bracket_num:
                    Ar1_end_num = idx
                    break
            smiles_Ar1 = Fphamidol_M5_smlies[2:Ar1_end_num]
            Fphamidol_M5_smlies = Fphamidol_M5_smlies.replace(smiles_Ar1, '')

            left_bracket_num = 0
            right_bracket_num = 0
            Ar2_end_num = 0
            for idx2, kr2_i in enumerate(Fphamidol_M5_smlies):
                if kr2_i == '(':
                    left_bracket_num += 1
                if kr2_i == ')':
                    right_bracket_num += 1
                if left_bracket_num != 0 and right_bracket_num != 0 and right_bracket_num - left_bracket_num == 1:
                    Ar2_end_num = idx2
                    break

            smiles_Ar2 = Fphamidol_M5_smlies[3: Ar2_end_num]
            Fphamidol_M5_smlies = Fphamidol_M5_smlies.replace(smiles_Ar2, '')

            nums_Ar1 = re.findall(r'\d+', smiles_Ar1)
            nums_Ar1 = sorted(list(set(nums_Ar1)))

            nums_Ar2 = re.findall(r'\d+', smiles_Ar2)
            nums_Ar2 = sorted(list(set(nums_Ar2)))

            nums_he = re.findall(r'\d+', smiles_he)
            nums_he = sorted(list(set(nums_he)))

            for i in nums_Ar1:
                smiles_Ar1 = smiles_Ar1.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X
            for i in nums_Ar2:
                smiles_Ar2 = smiles_Ar2.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X
            for i in nums_he:
                smiles_he = smiles_he.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X

            ########### splicing M5 ###########
            kr1_idx = SMILES.find('[Kr]')
            SMILES_M5 = SMILES[:kr1_idx] + smiles_Ar1 + SMILES[kr1_idx + len('[Kr]'):]
            SMILES_M5 = SMILES_M5.replace('[Kr]', smiles_Ar2)
            SMILES_M5 = SMILES_M5.replace('[He]', smiles_he)
            ########### splicing M5 ###########

            for line_M2 in Fphamidol_M2_smlies_and_Name:  # M2 layer
                Fphamidol_M2_smlies = line_M2.split()[0]
                name_M2 = line_M2.split()[1]

                ### for Ad ###
                if Fphamidol_M2_smlies.count('[Ad]') != 0:
                    Fphamidol_M2_smlies = Fphamidol_M2_smlies.replace('[Ad]', '[V](I)(I)I')
                    Ad_num += 1
                ### for Ad ###

                smiles_ne = Fphamidol_M2_smlies[1:-2]

                nums_ne = re.findall(r'\d+', smiles_ne)
                nums_ne = sorted(list(set(nums_ne)))
                if nums_ne.count('2') != 0:
                    nums_ne.insert(0, nums_ne.pop(nums_ne.index('2')))
                for i_ne in nums_ne:
                    smiles_ne = smiles_ne.replace(i_ne, '%2' + f'{i_ne}')  # 替换成环数字为 %2X

                ########### splicing M2 ###########
                SMILES_M5M2 = SMILES_M5.replace('C([Ne])', smiles_ne)
                ########### splicing M2 ###########

                for line_M1 in Fphamidol_M1_smlies_and_Name:  # M1 layer
                    Fphamidol_M1_smlies = line_M1.split()[0]
                    name_M1 = line_M1.split()[1]

                    ### for Ad ###
                    if Fphamidol_M1_smlies.count('[Ad]') != 0:
                        Fphamidol_M1_smlies = Fphamidol_M1_smlies.replace('[Ad]', '[V](I)(I)I')
                        Ad_num += 1
                    ### for Ad ###

                    Fphamidol_M1_smlies = Fphamidol_M1_smlies[Fphamidol_M1_smlies.index('N'):]

                    left_bracket_num = 0
                    right_bracket_num = 0
                    ce_end_num = 0
                    for idx, ce_i in enumerate(Fphamidol_M1_smlies):
                        if ce_i == '(':
                            left_bracket_num += 1
                        if ce_i == ')':
                            right_bracket_num += 1
                        if left_bracket_num != 0 and right_bracket_num != 0 and right_bracket_num == left_bracket_num:
                            ce_end_num = idx
                            break
                    smiles_ce = Fphamidol_M1_smlies[2:ce_end_num]

                    nums_ce = re.findall(r'\d+', smiles_ce)
                    nums_ce = sorted(list(set(nums_ce)))
                    if nums_ce.count('3') != 0:
                        nums_ce.insert(0, nums_ce.pop(nums_ce.index('3')))
                    for i_ce in nums_ce:
                        smiles_ce = smiles_ce.replace(i_ce, '%3' + f'{i_ce}')  # 替换成环数字为 %3X

                    ########### splicing M1 ###########
                    SMILES_M5M2M1 = SMILES_M5M2.replace('[Ce]', smiles_ce)
                    ########### splicing M1 ###########

                    new_name = f'{name_M5}-{name_M2}-{name_M1}'
                    new_name_write = f'{framework}-{new_name}'

                    if Ad_num > 0:
                        SMILES_M5M2M1_write = SMILES_M5M2M1.replace('[V](I)(I)I', big_structrue_smiles['Ad'])
                        with open('f-phamidol_final_smiles.txt', 'a') as f:
                            f.write('%15s' % SMILES_M5M2M1_write.replace('S+', 'Ir') + '%29s' % f'{new_name_write}\n')
                    else:
                        with open('f-phamidol_final_smiles.txt', 'a') as f:
                            f.write('%15s' % SMILES_M5M2M1.replace('S+', 'Ir') + '%29s' % f'{new_name_write}\n')

                    smiles_to_3D(SMILES_M5M2M1, framework, new_name, path, planar=planar)

    if framework == 'NNP':

        with open('NNP_Aminophosphine.txt', 'r') as Liu_Amino:
            Liu_Amino_smlies_and_Name = Liu_Amino.readlines()
            for lineAmino in Liu_Amino_smlies_and_Name:
                if lineAmino == '\n':
                    Liu_Amino_smlies_and_Name.remove(lineAmino)

        with open('NNP_Aldehyde.txt', 'r') as Liu_Alde:
            Liu_Alde_smlies_and_Name = Liu_Alde.readlines()
            for lineAlde in Liu_Alde_smlies_and_Name:
                if lineAlde == '\n':
                    Liu_Alde_smlies_and_Name.remove(lineAlde)

        for line_Amino in Liu_Amino_smlies_and_Name:  # Liu_Amino layer
            Liu_Amino_smlies = line_Amino.split()[0]
            name_Liu_Amino = line_Amino.split()[1]

            # global Ad_num
            Ad_num = 0

            ### for Ad ###
            if Liu_Amino_smlies.count('[Ad]') != 0:
                Liu_Amino_smlies = Liu_Amino_smlies.replace('[Ad]', '[V](I)(I)I')
                Ad_num += 1
            ### for Ad ###

            with open('NNP_final_smiles.txt', 'a') as f:
                f.write(f'\n{name_Liu_Amino}\n')

            if Liu_Amino_smlies.count('N[C@@H]') != 0:
                SMILES = '[C@@H]([He])([NH+]([Mn]12)CC3=[N+]2C([Ne])=C([Ne])N3)[13C]=[13C][P+]1([Kr])[Kr]'

            else:
                SMILES = '[C@H]([He])([NH+]([Mn]12)CC3=[N+]2C([Ne])=C([Ne])N3)[13C]=[13C][P+]1([Kr])[Kr]'

            Liu_Amino_smlies = Liu_Amino_smlies[Liu_Amino_smlies.index('['):]

            left_bracket_num = 0
            right_bracket_num = 0
            he_end_num = 0
            for idx, he_i in enumerate(Liu_Amino_smlies):
                if he_i == '(':
                    left_bracket_num += 1
                if he_i == ')':
                    right_bracket_num += 1
                if left_bracket_num != 0 and right_bracket_num != 0 and right_bracket_num == left_bracket_num:
                    he_end_num = idx
                    break

            smiles_he = Liu_Amino_smlies[Liu_Amino_smlies.index('(') + 1:he_end_num]

            Liu_Amino_smlies = Liu_Amino_smlies[Liu_Amino_smlies.index('P'):]

            left_bracket_num = 0
            right_bracket_num = 0
            Ar1_end_num = 0
            for idx, kr_i in enumerate(Liu_Amino_smlies):
                if kr_i == '(':
                    left_bracket_num += 1
                if kr_i == ')':
                    right_bracket_num += 1
                if left_bracket_num != 0 and right_bracket_num != 0 and left_bracket_num == right_bracket_num:
                    Ar1_end_num = idx
                    break
            smiles_Ar1 = Liu_Amino_smlies[2:Ar1_end_num]
            Liu_Amino_smlies = Liu_Amino_smlies.replace(smiles_Ar1, '')

            left_bracket_num = 0
            right_bracket_num = 0
            Ar2_end_num = 0
            for idx2, kr2_i in enumerate(Liu_Amino_smlies):
                if kr2_i == '(':
                    left_bracket_num += 1
                if kr2_i == ')':
                    right_bracket_num += 1
                if left_bracket_num != 0 and right_bracket_num != 0 and right_bracket_num - left_bracket_num == 1:
                    Ar2_end_num = idx2
                    break

            smiles_Ar2 = Liu_Amino_smlies[3: Ar2_end_num]

            nums_Ar1 = re.findall(r'\d+', smiles_Ar1)
            nums_Ar1 = sorted(list(set(nums_Ar1)))

            nums_Ar2 = re.findall(r'\d+', smiles_Ar2)
            nums_Ar2 = sorted(list(set(nums_Ar2)))

            nums_he = re.findall(r'\d+', smiles_he)
            nums_he = sorted(list(set(nums_he)))

            for i in nums_Ar1:
                smiles_Ar1 = smiles_Ar1.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X
            for i in nums_Ar2:
                smiles_Ar2 = smiles_Ar2.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X
            for i in nums_he:
                smiles_he = smiles_he.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X

            ########### splicing Liu_Amino ###########
            kr1_idx = SMILES.find('[Kr]')
            SMILES_Liu_Amino = SMILES[:kr1_idx] + smiles_Ar1 + SMILES[kr1_idx + len('[Kr]'):]
            SMILES_Liu_Amino = SMILES_Liu_Amino.replace('[Kr]', smiles_Ar2)
            SMILES_Liu_Amino = SMILES_Liu_Amino.replace('[He]', smiles_he)
            ########### splicing Liu_Amino ###########

            for line_Alde in Liu_Alde_smlies_and_Name:  # Alde layer
                Liu_Alde_smlies = line_Alde.split()[0]
                name_Liu_Alde = line_Alde.split()[1]

                ### for Ad ###
                if Liu_Alde_smlies.count('[Ad]') != 0:
                    Liu_Alde_smlies = Liu_Alde_smlies.replace('[Ad]', '[V](I)(I)I')
                    Ad_num += 1
                ### for Ad ###

                smiles_ne1 = Liu_Alde_smlies[3:]
                smiles_ne2 = Liu_Alde_smlies[3:]

                nums_ne1 = re.findall(r'\d+', smiles_ne1)
                nums_ne1 = sorted(list(set(nums_ne1)))
                if nums_ne1.count('2') != 0:
                    nums_ne1.insert(0, nums_ne1.pop(nums_ne1.index('2')))
                for i_ne in nums_ne1:
                    smiles_ne1 = smiles_ne1.replace(i_ne, '%2' + f'{i_ne}')  # 替换成环数字为 %2X

                nums_ne2 = re.findall(r'\d+', smiles_ne2)
                nums_ne2 = sorted(list(set(nums_ne2)))
                if nums_ne2.count('3') != 0:
                    nums_ne2.insert(0, nums_ne2.pop(nums_ne2.index('3')))
                for i_ne in nums_ne2:
                    smiles_ne2 = smiles_ne2.replace(i_ne, '%3' + f'{i_ne}')  # 替换成环数字为 %3X

                ########### splicing M2 ###########
                ne1_idx = SMILES_Liu_Amino.find('[Ne]')
                SMILES_Liu_Amino_Alde = SMILES_Liu_Amino[:ne1_idx] + smiles_ne1 + SMILES_Liu_Amino[
                                                                                  ne1_idx + len('[Ne]'):]
                SMILES_Liu_Amino_Alde = SMILES_Liu_Amino_Alde.replace('[Ne]', smiles_ne2)
                ########### splicing M2 ###########

                new_name = f'{name_Liu_Amino}-{name_Liu_Alde}'
                new_name_write = f'{framework}-{new_name}'

                if Ad_num > 0:
                    SMILES_Liu_Amino_Alde_write = SMILES_Liu_Amino_Alde.replace('[V](I)(I)I',
                                                                                big_structrue_smiles['Ad'])
                    with open('NNP_final_smiles.txt', 'a') as f:
                        f.write('%15s' % SMILES_Liu_Amino_Alde_write + '%29s' % f'{new_name_write}\n')
                else:
                    with open('NNP_final_smiles.txt', 'a') as f:
                        f.write('%15s' % SMILES_Liu_Amino_Alde + '%29s' % f'{new_name_write}\n')

                smiles_to_3D(SMILES_Liu_Amino_Alde, framework, new_name, path, planar=planar)


def smiles_to_3D(SMILES, framework, name_PN, path, planar="S"):
    # framework_list = ['f-phamidol', 'NNP']
    # if framework_list.count(framework) == 0:
    #     print(f'The framwork is not supported, Supported frameworks are {framework_list}')
    #     exit()
    if framework == 'f-phamidol':
        # d_a_N2_c1 = None
        # gen_count = 0
        # d_a_N2_list = []
        # N2_chiral_count = 1
        # pattern_1 = r'\[[NPS].*?\]'
        # matches_1 = re.findall(pattern_1, SMILES)
        new_name = f'{framework}-{name_PN}'
        # dir_name = ['-'.join(map(str, row)) for row in new_name.split('-')[1:3]]
        dir_name = f"{new_name.split('-')[2]}"

        lujing = path

        xyz_path, mol_path = mkdir('f-phamidol', dir_name, lujing)

        # for k in matches_1:
        #     SMILES = SMILES.replace(k, f'{k[:-1]}' + '+]')  # 修改配位原子degree
        #     # print(SMILES)

        # with open('Fphamidol_final_smiles.txt', 'a') as f:
        #     f.write('%15s' % SMILES.replace('S+', 'Ir') + '%29s' % f'{new_name}\n')
        # can_smiles_1 = Chem.MolToSmiles(Chem.MolFromSmiles(SMILES))

        s_index = None
        Fe_index = None
        N1_index = None
        N2_index = None
        P_index = None
        P_neighbor = []
        n_index = []
        C1_index = 0  # first atom
        C1_neighbor_c = []
        c_index = []
        h_index = []
        sh_index = []
        N1_neighbor_c = []
        N2_neighbor_c = []
        S_N1_C1_C1neighbor1 = []
        pc_index = []
        v_index_list = []
        N1_neighbors_remake = []

        if Ad_num > 0:
            mol_big = AllChem.MolFromSmiles(SMILES)  # 标记对应Ad的[V]的位置
            for v_i, atom in enumerate(mol_big.GetAtoms()):
                if atom.GetSymbol() == 'V':
                    v_index_list.append(v_i)
            SMILES = SMILES.replace('[V]', 'C')

        mol_1 = AllChem.MolFromSmiles(SMILES)

        mol_2 = AllChem.AddHs(mol_1)

        for atom in mol_2.GetAtoms():
            if atom.GetSymbol() == 'P':
                s_count = 0
                for p_i2 in atom.GetNeighbors():
                    if p_i2.GetSymbol() == 'S':
                        s_count += 1
                        s_index = p_i2.GetIdx()
                        break
                if s_count != 0:
                    P_index = atom.GetIdx()
                    break

        # 找到S连的两个N
        for neighbor in mol_2.GetAtomWithIdx(s_index).GetNeighbors():
            if neighbor.GetSymbol() == 'N':
                struc_N_label = neighbor.GetIdx()
                n_index.append(struc_N_label)
        n_index.sort()
        N1_index = n_index[0]
        N2_index = n_index[1]

        # N1相邻C
        N1_neighbors = [neighbor.GetIdx() for neighbor in mol_2.GetAtomWithIdx(N1_index).GetNeighbors()]
        N1_neighbors.sort()
        for atom in N1_neighbors:
            if mol_2.GetAtomWithIdx(atom).GetSymbol() == 'C':
                N1_neighbor_c.append(atom)
        N1_neighbor_c.sort()

        # N2相邻C
        for neighbor in mol_2.GetAtomWithIdx(N2_index).GetNeighbors():
            if neighbor.GetSymbol() == 'C':
                struc_c_label = neighbor.GetIdx()
                N2_neighbor_c.append(struc_c_label)
        N2_neighbor_c.sort()

        N1_neighbors_remake = [C1_index, s_index, N1_neighbor_c[-1]]
        for i_1 in N1_neighbors:
            if N1_neighbors_remake.count(i_1) == 0:
                N1_neighbors_remake.append(i_1)

        d_a_frame_list = [C1_index, N1_index, N1_neighbor_c[-1], N2_neighbor_c[0]]

        # C1相邻C
        for neighbor in mol_2.GetAtomWithIdx(C1_index).GetNeighbors():
            if neighbor.GetSymbol() == 'C':
                struc_c_label = neighbor.GetIdx()
                C1_neighbor_c.append(struc_c_label)
        C1_neighbor_c.sort()

        # S相邻H
        for neighbor in mol_2.GetAtomWithIdx(s_index).GetNeighbors():
            if neighbor.GetSymbol() == 'H':
                struc_C_label = neighbor.GetIdx()
                sh_index.append(struc_C_label)
        sh_index.sort()

        # P相邻C
        for neighbor in mol_2.GetAtomWithIdx(P_index).GetNeighbors():
            if neighbor.GetSymbol() == 'C':
                struc_C_label = neighbor.GetIdx()
                pc_index.append(struc_C_label)
        pc_index.sort()

        S_N1_C1_C1neighbor1 = [s_index, N1_index, C1_index, C1_neighbor_c[1]]

        if len(N1_neighbor_c) == 0 or len(N2_neighbor_c) == 0 or len(C1_neighbor_c) < 2 or len(sh_index) != 2 or len(
                pc_index) < 1:
            raise RuntimeError(f"{new_name}: key atom environment incomplete")

        #### coord_map Deprecated with increase in computation

        # coord_map = {
        #     pc_index[0]: Point3D(0.44640000, -1.66660000, -0.19630000),
        #     C1_neighbor_c[-1]: Point3D(0.94440000, -0.61990000, 0.78300000),
        #     P_index: Point3D(-0.85020000, -0.96590000, -1.20430000)
        # }
        coord_map = {}

        AllChem.EmbedMolecule(mol_2, ignoreSmoothingFailures=True, clearConfs=True, maxAttempts=1000,
                              useRandomCoords=True, coordMap=coord_map)
        Chem.MolToMolFile(mol_2, str(mol_path / f'{new_name}.mol'))

        convert_mol_to_xyz(mol_path / f'{new_name}.mol',
                           xyz_path / f'{new_name}.xyz')

        cp2Fe_idx13 = [a.GetIdx() for a in mol_2.GetAtoms() if a.GetIsotope() == 13]

        max_trials = 200
        success = False

        for trial in range(max_trials):

            connectivity_matrix, _, x, y, z = connectivity_matrix_build(xyz_path / f'{new_name}.xyz',
                                                                        bond_threshold=2.6,
                                                                        skip_h=True)

            # d_a_feN1 = dihedral_angle(xyz_path / f'{new_name}.xyz', d_a_fe_atom_list)
            d_a_N1_neighbors_remake = dihedral_angle(xyz_path / f'{new_name}.xyz', N1_neighbors_remake)

            d_a_frame = dihedral_angle(xyz_path / f'{new_name}.xyz', d_a_frame_list)

            d_a_S_N1_C1_C1neighbor1 = dihedral_angle(xyz_path / f'{new_name}.xyz', S_N1_C1_C1neighbor1)

            ba = float(str(angle_calculate(xyz_path / f'{new_name}.xyz', P_index, s_index, N2_index)))

            d_a_sh1_atom_list = [N1_index, s_index, P_index, sh_index[0]]
            d_a_sh2_atom_list = [N1_index, s_index, P_index, sh_index[1]]
            d_a_sh1 = dihedral_angle(xyz_path / f'{new_name}.xyz', d_a_sh1_atom_list)
            d_a_sh2 = dihedral_angle(xyz_path / f'{new_name}.xyz', d_a_sh2_atom_list)
            diff1 = abs(abs(d_a_sh1) - 90)
            diff2 = abs(abs(d_a_sh2) - 90)

            # if abs(d_a_feN1) > 90.0 or d_a_feN1 < 0.0:
            # if d_a_feN1 < 0.0:

            if d_a_N1_neighbors_remake > 0:
                print(f'{new_name}N1手性不对')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            elif abs(d_a_frame) < 140:  # 自己用的时候注释掉掉
                print(f'{new_name}骨架较扭曲')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            elif abs(ba) < 130:
                print(f'{new_name}平面较扭曲')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            elif d_a_S_N1_C1_C1neighbor1 > 30:
                print(f'{new_name}可能导致拼接茂环重叠')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            else:
                v_index_list_new = []
                with open(xyz_path / f'{new_name}.xyz', 'r') as file:
                    lines = file.readlines()

                    if Ad_num > 0:
                        for c_v in v_index_list:  # 重新标记Ad相关的几个位置原子
                            lines[c_v + 2] = lines[c_v + 2].replace('C', 'V')
                        for line_index, line_xyz in enumerate(lines):
                            if line_xyz.count('V') != 0:
                                v_index_list_new.append(line_index - 2)

                    for idx_13 in cp2Fe_idx13:  # 重新标记[13C]相关的几个位置原子
                        lines[idx_13 + 2] = lines[idx_13 + 2].replace('C', '[13C]')

                    lines[s_index + 2] = lines[s_index + 2].replace('S', 'Ir')
                    # for num, lin in enumerate(lines):
                    #     if lin == '\n':
                    #         lines.pop(num)
                    lines = [lin for lin in lines if lin != '\n']

                    if diff1 > diff2:  # sh_index[0]被舍弃
                        atom_sym_start = sh_index[1]
                        lines.pop(sh_index[1] + 2)
                        lines.pop(sh_index[0] + 2)

                    else:  # sh_index[1]被舍弃
                        lines.pop(sh_index[1] + 2)
                        lines.pop(sh_index[0] + 2)
                        atom_sym_start = sh_index[0]

                    # atom_sym_target_cood = [round(float(2 * x[S_index] - x[atom_sym_start]), 5),
                    #                         round(float(2 * y[S_index] - y[atom_sym_start]), 5),
                    #                         round(float(2 * z[S_index] - z[atom_sym_start]), 5)]

                    vector_sh_start = np.array([x[atom_sym_start] - x[s_index],
                                                y[atom_sym_start] - y[s_index],
                                                z[atom_sym_start] - z[s_index]])
                    vector_sh_target = vector_sh_start * 2 / 3

                    atom_sym_start_new_coord = np.round(np.array([x[s_index], y[s_index], z[s_index]]) +
                                                        vector_sh_target, 5)
                    atom_sym_target_cood = np.round(np.array([x[s_index], y[s_index], z[s_index]]) - vector_sh_target,
                                                    5)

                    atom_sym_start_new = f"H {' '.join(map(str, atom_sym_start_new_coord))}"
                    atom_sym_target = f"H {' '.join(map(str, atom_sym_target_cood))}"

                    lines.append(f'\n{atom_sym_target}\n')
                    lines.append(f'{atom_sym_start_new}\n')

                # 打开文件写入标记后的坐标用于之后替换
                with open(xyz_path / f'{new_name}.xyz', 'w') as file:
                    for line in lines:
                        # # 仅替换原子行（排除第一行的原子数量和第二行的注释）
                        # if line.strip() and not line[0].isdigit() and not line[1].isdigit():
                        #     parts = line.split()
                        #     if parts[0] == 'S':
                        #         parts[0] = 'Ir'
                        #     file.write(' '.join(parts) + '\n')
                        # else:
                        file.write(line)

                if Ad_num > 0:

                    n_before_ad = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')  # 拼接前原子数

                    connectivity_matrix, element, _, _, _ = connectivity_matrix_build(xyz_path / f'{new_name}.xyz',
                                                                                      bond_threshold=2.6,
                                                                                      skip_h=True)
                    splicing_ad(xyz_path / f'{new_name}.xyz', v_index_list_new, mol_2, connectivity_matrix)

                    n_after_ad = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')

                    ad_group_size = len(big_structrue_models['Ad']) - 1  # 每个 Ad 实际拼进去的原子数
                    n_ad_group = len(v_index_list_new)

                    # 拼完 Ad 时，所有 Ad 在 xyz 尾部
                    ad_groups = []
                    ad_start = n_after_ad - n_ad_group * ad_group_size
                    for k in range(n_ad_group):
                        start = ad_start + k * ad_group_size
                        end = start + ad_group_size
                        ad_groups.append(list(range(start, end)))

                    splicing_cp2fe(xyz_path / f'{new_name}.xyz', planar=planar, mirror_axis="y")

                    n_final = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')

                    cp2fe_group_size = len(big_structrue_models['Cp2Fe'])
                    cp2fe_group = list(range(n_final - cp2fe_group_size, n_final))

                    # splicing_cp2fe 会删掉两个 [13C]，它们在 Ad 前面，所以 Ad 索引整体前移 2
                    ad_groups_final = [[idx - 2 for idx in grp] for grp in ad_groups]

                    fragment_groups = ad_groups_final + [cp2fe_group]

                else:
                    splicing_cp2fe(xyz_path / f'{new_name}.xyz', planar=planar, mirror_axis="y")

                    n_final = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')
                    cp2fe_group_size = len(big_structrue_models['Cp2Fe'])
                    cp2fe_group = list(range(n_final - cp2fe_group_size, n_final))

                    fragment_groups = [cp2fe_group]

                clash_exists, clash_score = clash_check_by_fragments(xyz_path / f'{new_name}.xyz',
                                                                     fragment_groups=fragment_groups,
                                                                     scale=0.40,
                                                                     skip_h=False)
                if clash_exists:
                    print(f'{new_name} 拼接后碰撞')
                    re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)
                    continue

                rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}.xyz')
                if rdkit_mol:
                    save_to_mol(rdkit_mol, mol_path / f'{new_name}.mol')

                print(f'{new_name} Done')
                success = True
                break

        if not success:
            print(f"Failed to generate a valid structure of {new_name} within max_trials.")

    if framework == 'NNP':
        new_name = f'{framework}-{name_PN}'
        dir_name = new_name.split('-')[1]
        lujing = path

        xyz_path, mol_path = mkdir('NNP', dir_name, lujing)

        # with open('LiuPNN_final_smiles.txt', 'a') as f:
        #     f.write('%15s' % SMILES + '%29s' % f'{new_name}\n')
        # can_smiles_1 = Chem.MolToSmiles(Chem.MolFromSmiles(SMILES))

        Mn_index = None
        Fe_index = None
        N1_index = None
        N2_index = None
        P_index = None
        n_index = []
        C1_index = 0  # first atom
        C1_neighbor_c = []
        c_index = []
        h_index = []
        MnC_index = []
        N1_neighbor_c = []
        pc_index = []
        # visited_atoms = []
        # Mn_neighbor_h = []
        # Mn_neighbor_c = []
        v_index_list = []

        if Ad_num > 0:
            mol_big = AllChem.MolFromSmiles(SMILES)  # 标记对应Ad的[V]的位置
            for v_i, atom in enumerate(mol_big.GetAtoms()):
                if atom.GetSymbol() == 'V':
                    v_index_list.append(v_i)
            SMILES = SMILES.replace('[V]', 'C')

        mol_1 = AllChem.MolFromSmiles(SMILES)

        mol_2 = AllChem.AddHs(mol_1)

        for p_i, atom in enumerate(mol_2.GetAtoms()):
            if atom.GetSymbol() == 'P':
                mn_count = 0
                for p_i2 in atom.GetNeighbors():
                    if p_i2.GetSymbol() == 'Mn':
                        mn_count += 1
                        Mn_index = p_i2.GetIdx()
                        break
                if mn_count != 0:
                    P_index = atom.GetIdx()
                    break

        # traverse_molecule(mol_2.GetAtomWithIdx(Fe_neighbors[-1]), visited_atoms, Fe_index)  # 遍历茂环原子

        for neighbor in mol_2.GetAtomWithIdx(Mn_index).GetNeighbors():
            if neighbor.GetSymbol() == 'N':
                struc_N_label = neighbor.GetIdx()
                n_index.append(struc_N_label)
        n_index.sort()
        N1_index = n_index[0]
        N2_index = n_index[1]

        N1_neighbors = [neighbor.GetIdx() for neighbor in mol_2.GetAtomWithIdx(N1_index).GetNeighbors()]
        N1_neighbors.sort()
        for atom in N1_neighbors:
            if mol_2.GetAtomWithIdx(atom).GetSymbol() == 'C':
                N1_neighbor_c.append(atom)
        N1_neighbor_c.sort()

        for neighbor in mol_2.GetAtomWithIdx(C1_index).GetNeighbors():
            if neighbor.GetSymbol() == 'C':
                struc_c_label = neighbor.GetIdx()
                C1_neighbor_c.append(struc_c_label)
        C1_neighbor_c.sort()

        for neighbor in mol_2.GetAtomWithIdx(Mn_index).GetNeighbors():
            if neighbor.GetSymbol() == 'C':
                struc_C_label = neighbor.GetIdx()
                MnC_index.append(struc_C_label)
        MnC_index.sort()
        P_Mn_N1_C1 = [P_index, Mn_index, N1_index, C1_index]

        for neighbor in mol_2.GetAtomWithIdx(P_index).GetNeighbors():
            if neighbor.GetSymbol() == 'C':
                struc_C_label = neighbor.GetIdx()
                pc_index.append(struc_C_label)
        pc_index.sort()

        coord_map = {P_index: Point3D(-2.77172300, -1.13263900, -0.09478900),
                     n_index[1]: Point3D(0.36463400, -0.71185100, 0.15196400),
                     n_index[0]: Point3D(-1.08598300, 1.42943700, -0.75251600),
                     Mn_index: Point3D(-1.37215100, 0.23417800, 1.00487000),
                     # pc_index[0]: Point3D(-3.43452100, -0.38434400, -1.62121700),
                     # C1_neighbor_c[-1]: Point3D(-3.05475166, 0.96976168, -2.17101064)
                     }

        AllChem.EmbedMolecule(mol_2, ignoreSmoothingFailures=True, clearConfs=True, maxAttempts=10000,
                              useRandomCoords=True, coordMap=coord_map)
        Chem.MolToMolFile(mol_2, str(mol_path / f'{new_name}.mol'))

        convert_mol_to_xyz(mol_path / f'{new_name}.mol',
                           xyz_path / f'{new_name}.xyz')

        cp2Fe_idx13 = [a.GetIdx() for a in mol_2.GetAtoms() if a.GetIsotope() == 13]

        max_trials = 200
        success = False

        for trial in range(max_trials):

            _, x, y, z = connectivity_matrix_build(xyz_path / f'{new_name}.xyz',
                                                   bond_threshold=2.6, skip_h=True, skip_cm=True)

            # d_a_CCC1N1 = dihedral_angle(xyz_path / f'{new_name}.xyz', d_a_CCC1N1_list)
            d_a_PMnN1C1 = dihedral_angle(xyz_path / f'{new_name}.xyz', P_Mn_N1_C1)
            # d_a_CCC1N1_list = [pc_index[0], C1_neighbor_c[-1], C1_index, N1_index]

            ba_PMnN2 = float(str(angle_calculate(xyz_path / f'{new_name}.xyz', P_index, Mn_index, N2_index)))
            ba_PMnN1 = float(str(angle_calculate(xyz_path / f'{new_name}.xyz', P_index, Mn_index, N1_index)))

            d_a_N1_neighbors_remake = dihedral_angle(xyz_path / f'{new_name}.xyz', N1_neighbors)

            if d_a_N1_neighbors_remake < 0:
                print(f'{new_name}N1手性不对')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            # elif d_a_CCC1N1 < 0:
            #     print(f'{new_name}HeC原子取向朝上')
            #
            #     random_integer = np.random.randint(1, 1000000)
            #     AllChem.EmbedMolecule(mol_2, clearConfs=True, randomSeed=random_integer,
            #                           ignoreSmoothingFailures=True, maxAttempts=10000,
            #                           useRandomCoords=True, coordMap=coord_map)
            #     Chem.MolToMolFile(mol_2, str(mol_path / f'{new_name}.mol'))  # 记得换路径
            #     convert_mol_to_xyz(mol_path / f'{new_name}.mol',
            #                        xyz_path / f'{new_name}.xyz', c_index, h_index)

            elif d_a_PMnN1C1 < 30.0:
                print(f'{new_name}骨架形状不对')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            elif abs(ba_PMnN2 - ba_PMnN1) > 20.0:
                print(f'{new_name}配位模式错误')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

            else:
                v_index_list_new = []

                vector_N1Mn = np.array([-x[N1_index] + x[Mn_index],
                                        -y[N1_index] + y[Mn_index],
                                        -z[N1_index] + z[Mn_index]])

                new_N1C_coord = np.round(np.array([x[Mn_index], y[Mn_index], z[Mn_index]]) + vector_N1Mn * 0.8, 6)
                new_N1O_coord = np.round(np.array([x[Mn_index], y[Mn_index], z[Mn_index]]) + vector_N1Mn * 1.32, 6)

                vector_N2Mn = np.array([-x[N2_index] + x[Mn_index],
                                        -y[N2_index] + y[Mn_index],
                                        -z[N2_index] + z[Mn_index]])

                new_N2C_coord = np.round(np.array([x[Mn_index], y[Mn_index], z[Mn_index]]) + vector_N2Mn * 0.8, 6)
                new_N2O_coord = np.round(np.array([x[Mn_index], y[Mn_index], z[Mn_index]]) + vector_N2Mn * 1.32, 6)

                vector_PMn = np.array([-x[P_index] + x[Mn_index],
                                       -y[P_index] + y[Mn_index],
                                       -z[P_index] + z[Mn_index]])

                new_PH_coord = np.round(np.array([x[Mn_index], y[Mn_index], z[Mn_index]]) + vector_PMn * 0.66, 6)

                new_N1C = f"C {' '.join(map(str, new_N1C_coord))}"
                new_N1O = f"O {' '.join(map(str, new_N1O_coord))}"

                new_N2C = f"C {' '.join(map(str, new_N2C_coord))}"
                new_N2O = f"O {' '.join(map(str, new_N2O_coord))}"

                new_PH = f"H {' '.join(map(str, new_PH_coord))}"

                with open(xyz_path / f'{new_name}.xyz', 'r') as file:
                    lines = file.readlines()

                    if Ad_num > 0:
                        for c_v in v_index_list:  # 重新标记Ad相关的几个位置原子
                            lines[c_v + 2] = lines[c_v + 2].replace('C', 'V')
                        for line_index, line_xyz in enumerate(lines):
                            if line_xyz.count('V') != 0:
                                v_index_list_new.append(line_index - 2)

                    for idx_13 in cp2Fe_idx13:  # 重新标记[13C]相关的几个位置原子
                        lines[idx_13 + 2] = lines[idx_13 + 2].replace('C', '[13C]')

                    lines.append(f'\n{new_N1C}\n')
                    lines.append(f'{new_N1O}\n')
                    lines.append(f'{new_N2C}\n')
                    lines.append(f'{new_N2O}\n')
                    lines.append(f'{new_PH}\n')

                    count = 0
                    for l in lines:
                        if len(l.split()) == 4:
                            count += 1

                # 打开文件进行写操作
                with open(xyz_path / f'{new_name}.xyz', 'w') as file:
                    file.write(f'{str(count)}\n')
                    for line in lines[1:]:
                        # # 仅替换原子行（排除第一行的原子数量和第二行的注释）
                        # if line.strip() and not line[0].isdigit() and not line[1].isdigit():
                        #     parts = line.split()
                        #     if parts[0] == 'S':
                        #         parts[0] = 'Ir'
                        #     file.write(' '.join(parts) + '\n')
                        # else:
                        file.write(line)

                if Ad_num > 0:
                    n_before_ad = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')  # 拼接前原子数

                    connectivity_matrix, element, _, _, _ = connectivity_matrix_build(xyz_path / f'{new_name}.xyz',
                                                                                      bond_threshold=2.6,
                                                                                      skip_h=True)
                    splicing_ad(xyz_path / f'{new_name}.xyz', v_index_list_new, mol_2, connectivity_matrix)

                    n_after_ad = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')

                    ad_group_size = len(big_structrue_models['Ad']) - 1  # 每个 Ad 实际拼进去的原子数
                    n_ad_group = len(v_index_list_new)

                    # 拼完 Ad 时，所有 Ad 在 xyz 尾部
                    ad_groups = []
                    ad_start = n_after_ad - n_ad_group * ad_group_size
                    for k in range(n_ad_group):
                        start = ad_start + k * ad_group_size
                        end = start + ad_group_size
                        ad_groups.append(list(range(start, end)))

                    splicing_cp2fe(xyz_path / f'{new_name}.xyz', planar=planar, mirror_axis="y")

                    n_final = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')

                    cp2fe_group_size = len(big_structrue_models['Cp2Fe'])
                    cp2fe_group = list(range(n_final - cp2fe_group_size, n_final))

                    # splicing_cp2fe 会删掉两个 [13C]，它们在 Ad 前面，所以 Ad 索引整体前移 2
                    ad_groups_final = [[idx - 2 for idx in grp] for grp in ad_groups]

                    fragment_groups = ad_groups_final + [cp2fe_group]

                else:
                    splicing_cp2fe(xyz_path / f'{new_name}.xyz', planar=planar, mirror_axis="y")

                    n_final = count_atoms_in_xyz(xyz_path / f'{new_name}.xyz')
                    cp2fe_group_size = len(big_structrue_models['Cp2Fe'])
                    cp2fe_group = list(range(n_final - cp2fe_group_size, n_final))

                    fragment_groups = [cp2fe_group]

                clash_exists, clash_score = clash_check_by_fragments(xyz_path / f'{new_name}.xyz',
                                                                     fragment_groups=fragment_groups,
                                                                     scale=0.40,
                                                                     skip_h=True)
                if clash_exists:
                    print(f'{new_name} 拼接后碰撞，clash_score={clash_score:.4f}')
                    re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)
                    continue

                rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}.xyz')
                if rdkit_mol:
                    save_to_mol(rdkit_mol, mol_path / f'{new_name}.mol')

                print(f'{new_name} Done')
                success = True
                break

        if not success:
            print(f"Failed to generate a valid structure of {new_name} within max_trials.")


import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Generate initial 3D structures of ferrocene-containing catalysts."
    )

    parser.add_argument(
        "--framework",
        required=True,
        choices=["f-phamidol", "NNP"],
        help="Catalyst family."
    )

    parser.add_argument(
        "--planar",
        default="S",
        choices=["R", "S"],
        help="Planar chirality of the ferrocene fragment."
    )

    parser.add_argument(
        "--output",
        default="example",
        help="Directory for generated structures."
    )

    args = parser.parse_args()

    splicing(
        args.framework,
        args.output,
        planar=args.planar
    )

#
if __name__ == "__main__":
    main()


# if __name__ == "__main__":
#
#     t = time.perf_counter()
#
#     splicing('f-phamidol', r'D:\lpzwork\python\github\example')
#     splicing('NNP', r'D:\lpzwork\python\github\example')
#
#     print(f'coast: {time.perf_counter() - t:.8f}s')
