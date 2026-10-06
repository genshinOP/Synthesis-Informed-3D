import time
from rdkit import Chem
from rdkit.Chem import AllChem
import re
from rdkit.Geometry import Point3D
import numpy as np
import os
from pathlib import Path
import shutil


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


def mkdir(framework, path, dir_name=None):
    # new_name = f'{framework}-{name_PN}'
    # # dir_name = ['-'.join(map(str, row)) for row in new_name.split('-')[1:3]]
    # dir_name = new_name.split('-')[1]

    lujing = Path(path)

    if dir_name is not None:
        xyz_path = lujing / "xyz" / framework / dir_name
        mol_path = lujing / "mol" / framework / dir_name
    else:
        xyz_path = lujing / "xyz" / framework
        mol_path = lujing / "mol" / framework

    xyz_path.mkdir(parents=True, exist_ok=True)
    mol_path.mkdir(parents=True, exist_ok=True)

    return xyz_path, mol_path


def copy_and_rename_file(src_file, dst_file, new_file_name):
    src_file = Path(src_file)
    dst_file = Path(dst_file)

    if dst_file.exists():
        # print(f"文件 '{dst_file}' 已存在，将会被覆盖或跳过处理")
        # 可以选择跳过处理或者删除已存在的文件
        dst_file.unlink()  # 如果选择删除文件
        # return

    # 复制文件
    shutil.copy(src_file, dst_file)
    # shutil.copyfile(src_file, dst_file)

    # 重命名文件
    new_dst_file = dst_file.with_name(new_file_name)
    if new_dst_file.exists():
        # print(f"文件 '{dst_file}' 已存在，将会被覆盖或跳过处理")
        # 可以选择跳过处理或者删除已存在的文件
        new_dst_file.unlink()  # 如果选择删除文件
        # return
    dst_file.rename(new_dst_file)


def same_sign(num1, num2):
    if num1 > 0 and num2 > 0:
        return True
    elif num1 < 0 and num2 < 0:
        return True
    elif num1 == 0 and num2 == 0:
        return True
    else:
        return False


def count_atoms_in_xyz(xyz_file_path):
    return len(read_xyz(xyz_file_path))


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


def _branch_atom_indices(mol, start_idx, blocked_idx):
    """
    从 start_idx 出发做 BFS，但不穿过 blocked_idx。
    返回该支链包含的原子 idx。
    """
    visited = {blocked_idx}
    stack = [start_idx]
    branch = []

    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        branch.append(cur)

        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            nb_idx = nb.GetIdx()
            if nb_idx not in visited:
                stack.append(nb_idx)

    return sorted(branch)


def substituent_signature(mol, center_idx, neighbor_idx):
    """
    以 center_idx 为切断点，获取 neighbor_idx 所在支链的 canonical fragment SMILES。
    用它来判断两个取代基是否等价。
    """
    atoms = _branch_atom_indices(mol, neighbor_idx, center_idx)
    sig = Chem.MolFragmentToSmiles(
        mol,
        atomsToUse=atoms,
        rootedAtAtom=neighbor_idx,
        canonical=True,
        allHsExplicit=True
    )
    return sig


def need_two_sp3_conformers(mol, center_idx, metal_idx):
    """
    判断这个 sp3 配位中心是否值得生成 c1/c2 两种构象。
    规则：
    - 看 center_idx 除 metal_idx 之外的所有邻居支链
    - 如果这些支链里有重复，则认为该中心不需要生成两种构象
    - 只有全部不同，才返回 True
    """
    neighbor_ids = []
    for nb in mol.GetAtomWithIdx(center_idx).GetNeighbors():
        nb_idx = nb.GetIdx()
        if nb_idx != metal_idx:
            neighbor_ids.append(nb_idx)

    sigs = [substituent_signature(mol, center_idx, nb_idx) for nb_idx in neighbor_ids]

    return len(set(sigs)) == len(sigs)


def splicing_ad(xyz_file_path, v_index_list, mol_2, connectivity_matrix):
    extra_molecule = []

    # ---- 1. 先确定每个 V 原子要删掉的 I，以及真正连接的宿主原子 ----
    i_indices_to_delete = []
    anchor_map = {}  # old_v_idx -> old_anchor_idx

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
                               ['H', -2.90595823, 0.08440817, 0.00055900]]}

big_structrue_smiles = {'Ad': 'C%82%83C[C@H]%84C[C@H](C[C@H](C%84)C%83)C%82'}
global Ad_num


# Ad_num = 0


def splicing(framework, chiral, path):
    os.chdir(path)
    framework_list = ['spiro_4atom_sp3NPS', 'spiro_5atom_sp3NPS', 'spiro_6atom_sp3NPS',
                      'spiro_4atom_sp2NP', 'spiro_5atom_sp2NP', 'spiro_6atom_sp2NP']
    SMILES = None
    if framework_list.count(framework) == 0:
        print(f'The framwork is not supported, Supported frameworks are {framework_list}')
        exit()

    first_numbers = [re.search(r'\d', framework).group()]
    # if framework.count(f'spiro_{first_numbers[0]}atom_sp') != 0:

    if framework.count(f'spiro_{first_numbers[0]}atom_sp3') != 0:
        framework = f'spiro_{first_numbers[0]}atom_sp3'
        with open(f'spiro_{first_numbers[0]}atom_sp3_NPS.txt', 'r') as spiro_4atom_sp3_NPS:
            spiro_4atom_spn_NPS_smlies_and_Name = spiro_4atom_sp3_NPS.readlines()
            for line_4atom_sp3_NPS in spiro_4atom_spn_NPS_smlies_and_Name:
                if line_4atom_sp3_NPS == '\n':
                    spiro_4atom_spn_NPS_smlies_and_Name.remove(line_4atom_sp3_NPS)

    if framework.count(f'spiro_{first_numbers[0]}atom_sp2') != 0:
        framework = f'spiro_{first_numbers[0]}atom_sp2'
        with open(f'spiro_{first_numbers[0]}atom_sp2_NP.txt', 'r') as spiro_4atom_sp2_NP:
            spiro_4atom_spn_NPS_smlies_and_Name = spiro_4atom_sp2_NP.readlines()
            for line_4atom_sp2_N in spiro_4atom_spn_NPS_smlies_and_Name:
                if line_4atom_sp2_N == '\n':
                    spiro_4atom_spn_NPS_smlies_and_Name.remove(line_4atom_sp2_N)

    if framework.count(f'spiro_{first_numbers[0]}atom_sp3') != 0:
        with open(f'spiro_{first_numbers[0]}atom_sp3_P.txt', 'r') as spiro_4atom_sp3_P:
            spiro_4atom_sp3_P_smlies_and_Name = spiro_4atom_sp3_P.readlines()
            for line_4atom_sp3_P in spiro_4atom_sp3_P_smlies_and_Name:
                if line_4atom_sp3_P == '\n':
                    spiro_4atom_sp3_P_smlies_and_Name.remove(line_4atom_sp3_P)

    if framework.count(f'spiro_{first_numbers[0]}atom_sp2') != 0:
        with open(f'spiro_{first_numbers[0]}atom_sp2_P.txt', 'r') as spiro_4atom_sp3_P:
            spiro_4atom_sp3_P_smlies_and_Name = spiro_4atom_sp3_P.readlines()
            for line_4atom_sp3_P in spiro_4atom_sp3_P_smlies_and_Name:
                if line_4atom_sp3_P == '\n':
                    spiro_4atom_sp3_P_smlies_and_Name.remove(line_4atom_sp3_P)

    for line_P in spiro_4atom_sp3_P_smlies_and_Name:  # P layer
        spiro_4atom_sp3_P_smlies = line_P.split()[0]
        name_P = line_P.split()[1]

        global Ad_num
        Ad_num = 0

        ### for Ad ###
        if spiro_4atom_sp3_P_smlies.count('[Ad]') != 0:
            # spiro_4atom_sp3_P_smlies = spiro_4atom_sp3_P_smlies.replace('[Ad]', '[V](C)(C)C')
            spiro_4atom_sp3_P_smlies = spiro_4atom_sp3_P_smlies.replace('[Ad]', '[V](I)(I)I')
            Ad_num += 1
        ### for Ad ###

        with open('spiro_final_smiles.txt', 'a') as f:
            f.write(f'\n{name_P}\n')

        if chiral == 'R':
            SMILES = '[P@@+]1([Kr])([Kr])[Ir]2([H])([H])([H])[NH+](CC[N]2)C4=CC=CC5=C4[C@](CC6)(CC5)C7=C6C=CC=C17'
        if chiral == 'S':
            SMILES = '[P@@+]1([Kr])([Kr])[Ir]2([H])([H])([H])[NH+](CC[N]2)C4=CC=CC5=C4[C@@](CC6)(CC5)C7=C6C=CC=C17'

        spiro_4atom_sp3_P_smlies = spiro_4atom_sp3_P_smlies[spiro_4atom_sp3_P_smlies.index('P'):]

        left_bracket_num = 0
        right_bracket_num = 0
        Ar1_end_num = 0
        for idx, kr_i in enumerate(spiro_4atom_sp3_P_smlies):
            if kr_i == '(':
                left_bracket_num += 1
            if kr_i == ')':
                right_bracket_num += 1
            if left_bracket_num != 0 and right_bracket_num != 0 and left_bracket_num == right_bracket_num:
                Ar1_end_num = idx
                break
        smiles_Ar1 = spiro_4atom_sp3_P_smlies[2:Ar1_end_num]
        spiro_4atom_sp3_P_smlies = spiro_4atom_sp3_P_smlies.replace(smiles_Ar1, '')

        smiles_Ar2 = spiro_4atom_sp3_P_smlies[3:]

        nums_Ar1 = re.findall(r'\d+', smiles_Ar1)
        nums_Ar1 = sorted(list(set(nums_Ar1)))

        nums_Ar2 = re.findall(r'\d+', smiles_Ar2)
        nums_Ar2 = sorted(list(set(nums_Ar2)))

        for i in nums_Ar1:
            smiles_Ar1 = smiles_Ar1.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X
        for i in nums_Ar2:
            smiles_Ar2 = smiles_Ar2.replace(i, '%1' + f'{i}')  # 替换成环数字为 %1X

        ########### splicing spiro_4atom_sp3_P ###########
        kr1_idx = SMILES.find('[Kr]')
        SMILES_P = SMILES[:kr1_idx] + smiles_Ar1 + SMILES[kr1_idx + len('[Kr]'):]
        SMILES_P = SMILES_P.replace('[Kr]', smiles_Ar2)
        ########### splicing spiro_4atom_sp3_P ###########

        for line_NPS in spiro_4atom_spn_NPS_smlies_and_Name:  # spiro_4atom_sp3_NPS layer

            spiro_4atom_sp3_NPS_smlies = line_NPS.split()[0]
            name_NPS = line_NPS.split()[1]

            ### for Ad ###
            if spiro_4atom_sp3_NPS_smlies.count('[Ad]') != 0:
                spiro_4atom_sp3_NPS_smlies = spiro_4atom_sp3_NPS_smlies.replace('[Ad]', '[V](I)(I)I')
                Ad_num += 1
            ### for Ad ###

            nums_NPS = re.findall(r'\d+', spiro_4atom_sp3_NPS_smlies)
            nums_NPS = sorted(list(set(nums_NPS)))
            if nums_NPS.count('2') != 0:
                nums_NPS.insert(0, nums_NPS.pop(nums_NPS.index('2')))
            # 替换成环数字为 %2X
            for i_ne in nums_NPS:
                spiro_4atom_sp3_NPS_smlies = spiro_4atom_sp3_NPS_smlies.replace(i_ne, '%2' + f'{i_ne}')

            pattern_NPS = r'[NPS]'
            first_heteroatoms = [re.search(pattern_NPS, spiro_4atom_sp3_NPS_smlies).group(0)]

            heteroatoms = ['N', 'P', 'S']

            smile_list = list(spiro_4atom_sp3_NPS_smlies)
            for item, atom in enumerate(smile_list):
                if atom in heteroatoms:
                    if atom == 'P':
                        first_heteroatoms_index = item
                        smile_list.pop(first_heteroatoms_index)
                        smile_list.insert(first_heteroatoms_index, f'[N+]2')
                        spiro_4atom_sp3_NPS_smlies = ''.join(smile_list)
                        break
                    first_heteroatoms_index = item
                    smile_list.pop(first_heteroatoms_index)
                    smile_list.insert(first_heteroatoms_index, f'[{atom}+]2')
                    spiro_4atom_sp3_NPS_smlies = ''.join(smile_list)
                    break

            ########### splicing spiro_4atom_sp3_NPS ###########  不要开始的O=C，后续只要配位原子在第一个即可
            SMILES_P_PNS = SMILES_P.replace('C[N]2', spiro_4atom_sp3_NPS_smlies[3:])
            ########### splicing spiro_4atom_sp3_NPS ###########

            new_name = f'{name_P}-{name_NPS}'
            new_framework = framework + str(first_heteroatoms[0])

            new_framework_write = f'{chiral}-{new_framework}'
            new_name_write = f' {new_framework_write}-{new_name}'

            if Ad_num > 0:
                SMILES_P_PNS_write = SMILES_P_PNS.replace('[V](I)(I)I', big_structrue_smiles['Ad'])

                if first_heteroatoms[0] == "P":
                    SMILES_P_PNS_write = SMILES_P_PNS_write.replace("[N+]2", "[P+]2")

                with open('spiro_final_smiles.txt', 'a') as f:
                    f.write('%15s' % SMILES_P_PNS_write + '%29s' % f'{new_name_write}\n')
            else:
                if first_heteroatoms[0] == "P":
                    SMILES_P_PNS_write = SMILES_P_PNS.replace("[N+]2", "[P+]2")
                    with open('spiro_final_smiles.txt', 'a') as f:
                        f.write('%15s' % SMILES_P_PNS_write + '%29s' % f'{new_name_write}\n')
                else:
                    with open('spiro_final_smiles.txt', 'a') as f:
                        f.write('%15s' % SMILES_P_PNS + '%29s' % f'{new_name_write}\n')

            smiles_to_3D(SMILES_P_PNS, new_framework, new_name, chiral, path)


def smiles_to_3D(SMILES, framework, name_PN, chiral, path):
    # framework_list = ['spiro_4atom_sp3N', 'spiro_4atom_sp3P', 'spiro_4atom_sp3S', 'LanPNN']
    # if framework_list.count(framework) == 0:
    #     print(f'The framwork is not supported, Supported frameworks are {framework_list}')
    #     exit()
    if framework.count('atom_sp') != 0:
        sp3 = True
        d_a_N2_c1 = None
        gen_count = 0
        d_a_N2_list = []
        N2_chiral_count = 1
        N1H_index = None
        v_index_list = []

        if Ad_num > 0:
            mol_big = AllChem.MolFromSmiles(SMILES)
            for v_i, atom in enumerate(mol_big.GetAtoms()):
                if atom.GetSymbol() == 'V':
                    v_index_list.append(v_i)
            SMILES = SMILES.replace('[V]', 'C')

        new_framework = f'{chiral}-{framework}'
        new_name = f'{new_framework}-{name_PN}'
        # dir_name = name_PN

        xyz_path, mol_path = mkdir(new_framework, path)

        # with open('spiro_final_smiles.txt', 'a') as f:
        #     f.write('%15s' % SMILES + '%29s' % f'{new_name}\n')
        # can_smiles_1 = Chem.MolToSmiles(Chem.MolFromSmiles(SMILES))
        mol_1 = AllChem.MolFromSmiles(SMILES)

        mol_2 = AllChem.AddHs(mol_1)

        ir_index = None
        for i, atom in enumerate(mol_2.GetAtoms()):
            if atom.GetSymbol() == 'Ir':
                ir_index = i
                break

        # 找到甲基 C 原子和与它直接连接的 H 原子的序号
        c_index = []
        h_index = []
        for neighbor in mol_2.GetAtomWithIdx(ir_index).GetNeighbors():
            # if neighbor.GetSymbol() == 'C':
            if neighbor.GetSymbol() == 'H':
                struc_C_label = neighbor.GetIdx()
                c_index.append(struc_C_label)

        # for i in c_index:
        #     for neighbor in mol_2.GetAtomWithIdx(i).GetNeighbors():
        #         if neighbor.GetSymbol() == 'H':
        #             struc_H_label = neighbor.GetIdx()
        #             h_index.append(struc_H_label)
        # h_index.sort()

        # 找到 P 原子和 N 原子的序号
        p_index = 0
        nps_index = []

        for neighbor in mol_2.GetAtomWithIdx(ir_index).GetNeighbors():
            if neighbor.GetSymbol() == 'N':
                struc_N_label = neighbor.GetIdx()
                nps_index.append(struc_N_label)
        nps_index.sort()
        # print(p_index)
        # print(n_index)

        # if framework[-1] == 'P':
        #     for neighbor in mol_2.GetAtomWithIdx(ir_index).GetNeighbors():
        #         if neighbor.GetSymbol() == 'P':
        #             struc_P_label = neighbor.GetIdx()
        #             nps_index.append(struc_P_label)
        #     nps_index.remove(p_index)
        #     nps_index.sort()

        if framework[-1] == 'S':
            for neighbor in mol_2.GetAtomWithIdx(ir_index).GetNeighbors():
                if neighbor.GetSymbol() == 'S':
                    struc_S_label = neighbor.GetIdx()
                    nps_index.append(struc_S_label)
            nps_index.sort()

        generate_two_sp3_confs = False
        if framework[-1] != 'S' and framework.count('sp2') == 0:
            generate_two_sp3_confs = need_two_sp3_conformers(mol_2, nps_index[1], ir_index)

        coord_map = {
            p_index: Point3D(-0.52311233296530, 1.17525989666495, -0.15798781329521),
            nps_index[1]: Point3D(-1.40244900457888, -2.57477344667451, -2.08966356850125),
            nps_index[0]: Point3D(0.98229281075080, -1.65835682476025, -0.98261817593523),
            ir_index: Point3D(-1.07803809727475, -0.77407228153861, -1.31799962861399),
            c_index[0]: Point3D(-1.78068097, -1.56433561, 0.03459879),
            c_index[1]: Point3D(-0.45069105, -0.08617170, -2.77339503),
            c_index[2]: Point3D(-2.63151486, -0.15830929, -1.71683528)
        }

        # coord_map = {}

        AllChem.EmbedMolecule(mol_2, coordMap=coord_map, ignoreSmoothingFailures=True,
                              clearConfs=True, maxAttempts=1000000)
        Chem.MolToMolFile(mol_2, str(mol_path / f'{new_name}.mol'))

        convert_mol_to_xyz(mol_path / f'{new_name}.mol',
                           xyz_path / f'{new_name}.xyz', c_index, h_index)

        max_trials = 200
        success = False

        for trial in range(max_trials):

            connectivity_matrix, elements, x, y, z = connectivity_matrix_build(xyz_path / f'{new_name}.xyz',
                                                                               skip_h=False)

            count = 0
            spiro_C = None
            spiro_C_adjacent_atoms = []
            NPS_adjacent_atoms = []

            for i in range(len(elements)):  # 找螺环碳原子
                for j in range(len(elements)):
                    matrix_ij = connectivity_matrix[i, j]
                    if matrix_ij == 1 and elements[i] == 'C' and elements[j] == 'C':
                        count += 1
                if count < 5:
                    count = 0
                    continue
                else:
                    spiro_C = i
                    distance_CP = np.sqrt(
                        (x[spiro_C] - x[p_index]) ** 2 +
                        (y[spiro_C] - y[p_index]) ** 2 +
                        (z[spiro_C] - z[p_index]) ** 2
                    )
                    if distance_CP < 4.4:
                        for column_number, matrix_ij in enumerate(connectivity_matrix[spiro_C, :]):
                            if matrix_ij == 1:
                                spiro_C_adjacent_atoms.append(column_number)
                        break
                    else:
                        count = 0
                        continue

            spiro_C_adjacent_atoms.remove(spiro_C)

            # 找氨基N原子周围H原子
            N1H_neighbors = [neighbor.GetIdx() for neighbor in mol_2.GetAtomWithIdx(nps_index[0]).GetNeighbors()]
            for atom in N1H_neighbors:
                if mol_2.GetAtomWithIdx(atom).GetSymbol() == 'H':
                    N1H_index = atom
                    break

            P_Ir_N1_H_list = [p_index, ir_index, nps_index[0], N1H_index]

            # if framework[-1] != 'S' and framework.count('sp2') == 0:

            if generate_two_sp3_confs:
                NPS_adjacent_atoms = [neighbor.GetIdx() for neighbor in
                                      mol_2.GetAtomWithIdx(nps_index[1]).GetNeighbors()]

                # for column_number, matrix_ij in enumerate(connectivity_matrix[nps_index[1], :]):   # 找NPS原子周围原子
                #     if matrix_ij == 1:
                #         NPS_adjacent_atoms.append(column_number)
                # NPS_adjacent_atoms.remove(nps_index[1])

                d_a_N2 = dihedral_angle(xyz_path / f'{new_name}.xyz', NPS_adjacent_atoms)  # NPS手性判断部分
                d_a_N2_list.append(d_a_N2)
            else:
                pass

            #  -----------------------------------------------

            ba_list = []
            # ir_adjacent_atoms = []

            for N_index in nps_index:
                ba = angle_calculate(xyz_path / f'{new_name}.xyz', p_index, ir_index, N_index)
                ba_list.append(str(ba))

            # elements, coordinates = read_xyz(xyz_path / f'{new_name}.xyz')  # 八面体构型判断部分
            # for N_index in nps_index:
            #     ba = BiteAngle(coordinates, ir_index + 1, p_index + 1, N_index + 1)
            #     ba_list.append(str(ba))

            ba_list = [round(float(x), 2) for x in ba_list]
            ba_list = sorted(list(set(ba_list)))

            d_a_N1H = dihedral_angle(xyz_path / f'{new_name}.xyz', P_Ir_N1_H_list)  # P_Ir_N1_H判断部分

            d_a_spiro = dihedral_angle(xyz_path / f'{new_name}.xyz', spiro_C_adjacent_atoms)  # 手性判断部分

            with open(xyz_path / f'{new_name}.xyz', 'r') as f:  # 配位判断部分
                data = f.readlines()
                x = []
                y = []
                z = []
                for i in data[2:]:
                    x.append(float(i.split()[1]))
                    y.append(float(i.split()[2]))
                    z.append(float(i.split()[3]))
            distance_CN = np.sqrt(
                (x[spiro_C] - x[nps_index[1]]) ** 2 +
                (y[spiro_C] - y[nps_index[1]]) ** 2 +
                (z[spiro_C] - z[nps_index[1]]) ** 2
            )

            if ba_list[1] - ba_list[0] < 40.0:
                print(f'{new_name}八面体构型不正确')

                # Chem.MolToMolFile(mol_2, f'D:\lpzwork\python\zhangxumu\\bad_example\\bad_examples\\Octahedron\\{new_name}.mol')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                if generate_two_sp3_confs:
                    d_a_N2_list.pop(0)

            elif chiral == 'R' and d_a_spiro > 0:  # 手性判断部分,测试bad案例用<0
                print(f'{new_name}手性不正确')

                # Chem.MolToMolFile(mol_2, f'D:\lpzwork\python\zhangxumu\\bad_example\\bad_examples\\spiro\\{new_name}.mol')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                if generate_two_sp3_confs:
                    d_a_N2_list.pop(0)

            elif chiral == 'S' and d_a_spiro < 0:
                print(f'{new_name}手性不正确')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                if generate_two_sp3_confs:
                    d_a_N2_list.pop(0)

            elif distance_CN < 4.5:  # 配位判断部分1,测试bad案例用>4.5
                print(f'{new_name}CN距离不正确')

                # Chem.MolToMolFile(mol_2, f'D:\lpzwork\python\zhangxumu\\bad_example\\bad_examples\\CN_distance\\{new_name}.mol')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                if generate_two_sp3_confs:
                    d_a_N2_list.pop(0)

            elif chiral == 'R' and (d_a_N1H > 0 or abs(d_a_N1H) > 150):
                print(f'{new_name}N1H位置不正确')

                # Chem.MolToMolFile(mol_2, f'D:\lpzwork\python\zhangxumu\\bad_example\\bad_examples\\N1H\\{new_name}.mol')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                if generate_two_sp3_confs:
                    d_a_N2_list.pop(0)

            elif chiral == 'S' and (d_a_N1H < 0 or abs(d_a_N1H) > 150):
                print(f'{new_name}N1H位置不正确')

                re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                if generate_two_sp3_confs:
                    d_a_N2_list.pop(0)

            else:
                if generate_two_sp3_confs:
                    if sp3 and N2_chiral_count == 1:

                        copy_and_rename_file(mol_path / f'{new_name}.mol',
                                             mol_path / f'{new_name}-linshi.mol', f'{new_name}-c1.mol')
                        copy_and_rename_file(xyz_path / f'{new_name}.xyz',
                                             xyz_path / f'{new_name}-linshi.xyz', f'{new_name}-c1.xyz')

                        re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                        # os.rename(mol_path / f'{new_name}.mol', mol_path / f'{new_name}-c1.mol')
                        # os.rename(xyz_path / f'{new_name}.xyz', xyz_path / f'{new_name}-c1.xyz')
                        N2_chiral_count += 1
                        d_a_N2_c1 = d_a_N2_list[0]

                        if framework[-1] == 'P':
                            with open(xyz_path / f'{new_name}-c1.xyz', 'r') as xyz_r:
                                xyz_lines = xyz_r.readlines()
                            xyz_lines[nps_index[1] + 2] = xyz_lines[nps_index[1] + 2].replace('N', 'P')
                            with open(xyz_path / f'{new_name}-c1.xyz', 'w') as xyz_w:
                                for xyz_line in xyz_lines:
                                    xyz_w.write(xyz_line)

                            rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}-c1.xyz')
                            if rdkit_mol:
                                save_to_mol(rdkit_mol, mol_path / f'{new_name}-c1.mol')

                        if Ad_num > 0:
                            splicing_ad(xyz_path / f'{new_name}-c1.xyz', v_index_list, mol_2, connectivity_matrix)

                        rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}-c1.xyz')
                        if rdkit_mol:
                            save_to_mol(rdkit_mol, mol_path / f'{new_name}-c1.mol')

                        print(f'{new_name}-c1  done')
                        continue

                    if sp3 and N2_chiral_count == 2:
                        if same_sign(d_a_N2_c1, d_a_N2_list[1]):
                            d_a_N2_list.pop(0)

                            re_embed_current_structure(mol_2, mol_path, xyz_path, new_name, coord_map, c_index, h_index)

                            gen_count += 1

                            if gen_count > 19:
                                # copy_and_rename_file(mol_path / f'{new_name}-c1.mol',
                                #                      mol_path / f'{new_name}-linshi.mol', f'{new_name}-c2.mol')
                                # copy_and_rename_file(xyz_path / f'{new_name}-c1.xyz',
                                #                      xyz_path / f'{new_name}-linshi.xyz', f'{new_name}-c2.xyz')
                                with open(Path(path) / 'abnormol.txt', 'a') as af:
                                    af.write(f'Failed to generate the second conformation with {new_name}\n')
                                break
                            continue
                        else:
                            copy_and_rename_file(mol_path / f'{new_name}.mol',
                                                 mol_path / f'{new_name}-linshi.mol', f'{new_name}-c2.mol')
                            copy_and_rename_file(xyz_path / f'{new_name}.xyz',
                                                 xyz_path / f'{new_name}-linshi.xyz', f'{new_name}-c2.xyz')
                            # os.rename(mol_path / f'{new_name}.mol', mol_path / f'{new_name}-c2.mol')
                            # os.rename(xyz_path / f'{new_name}.xyz', xyz_path / f'{new_name}-c2.xyz')

                            if framework[-1] == 'P':
                                with open(xyz_path / f'{new_name}-c2.xyz', 'r') as xyz_r:
                                    xyz_lines = xyz_r.readlines()
                                xyz_lines[nps_index[1] + 2] = xyz_lines[nps_index[1] + 2].replace('N', 'P')
                                with open(xyz_path / f'{new_name}-c2.xyz', 'w') as xyz_w:
                                    for xyz_line in xyz_lines:
                                        xyz_w.write(xyz_line)

                                rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}-c2.xyz')
                                if rdkit_mol:
                                    save_to_mol(rdkit_mol, mol_path / f'{new_name}-c2.mol')

                            if Ad_num > 0:

                                splicing_ad(xyz_path / f'{new_name}-c2.xyz', v_index_list, mol_2, connectivity_matrix)

                                rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}-c2.xyz')
                                if rdkit_mol:
                                    save_to_mol(rdkit_mol, mol_path / f'{new_name}-c2.mol')

                            print(f'{new_name}-c2  done')
                            success = True
                            break
                else:

                    if framework[-1] == 'P':
                        with open(xyz_path / f'{new_name}.xyz', 'r') as xyz_r:
                            xyz_lines = xyz_r.readlines()
                        xyz_lines[nps_index[1] + 2] = xyz_lines[nps_index[1] + 2].replace('N', 'P')
                        with open(xyz_path / f'{new_name}.xyz', 'w') as xyz_w:
                            for xyz_line in xyz_lines:
                                xyz_w.write(xyz_line)

                        rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}.xyz')
                        if rdkit_mol:
                            save_to_mol(rdkit_mol, mol_path / f'{new_name}.mol')

                    if Ad_num > 0:

                        splicing_ad(xyz_path / f'{new_name}.xyz', v_index_list, mol_2, connectivity_matrix)

                        rdkit_mol = xyz_to_mol(xyz_path / f'{new_name}.xyz')
                        if rdkit_mol:
                            save_to_mol(rdkit_mol, mol_path / f'{new_name}.mol')

                    print(f'{new_name} Done')
                success = True
                break

        if not success:
            print(f"Failed to generate a valid structure of {new_name} within max_trials.")

        if generate_two_sp3_confs:
            if (mol_path / f'{new_name}.mol').exists():
                (mol_path / f'{new_name}.mol').unlink()
            if (xyz_path / f'{new_name}.xyz').exists():
                (xyz_path / f'{new_name}.xyz').unlink()


import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Generate initial 3D structures of spiro-based catalysts."
    )

    parser.add_argument(
        "--framework",
        required=True,
        choices=[
            "spiro_4atom_sp3NPS",
            "spiro_5atom_sp3NPS",
            "spiro_6atom_sp3NPS",
            "spiro_4atom_sp2NP",
            "spiro_5atom_sp2NP",
            "spiro_6atom_sp2NP",
        ],
        help="Catalyst framework to generate."
    )

    parser.add_argument(
        "--chirality",
        required=True,
        choices=["R", "S"],
        help="Spiro chirality."
    )

    parser.add_argument(
        "--output",
        default="example",
        help="Directory for generated structures."
    )

    args = parser.parse_args()

    splicing(
        args.framework,
        args.chirality,
        args.output
    )


# if __name__ == "__main__":
#     main()

if __name__ == "__main__":

    t = time.perf_counter()


    splicing('spiro_4atom_sp2NP', 'R', r'D:\lpzwork\python\github\example')
    # splicing('spiro_6atom_sp3NPS', 'R', r'D:\lpzwork\python\github\example')
    # splicing('spiro_6atom_sp2NP', 'R', r'D:\lpzwork\python\github\example')
    # splicing('spiro_6atom_sp2NP', 'S', r'D:\lpzwork\python\github\example')



    print(f'coast: {time.perf_counter() - t:.8f}s')
