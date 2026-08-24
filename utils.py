import scipy.io as sio
import os
import numpy as np
import torch
import logging
import random
from ssim_torch import ssim
import imageio.v2 as imageio
import re

def natural_sort_key(s):
    """
    自然排序的辅助函数，用于提取字符串中的数字部分。

    参数:
        s (str): 输入字符串。

    返回:
        list: 用于排序的键。
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

def generate_masks(mask_path, batch_size):
    mask = sio.loadmat(mask_path + '/mask.mat')
    mask = mask['mask']
    mask3d = np.tile(mask[:, :, np.newaxis], (1, 1, 16))
    mask3d = np.transpose(mask3d, [2, 0, 1])
    mask3d = torch.from_numpy(mask3d)
    [nC, H, W] = mask3d.shape
    mask3d_batch = mask3d.expand([batch_size, nC, H, W]).cuda().float()
    return mask3d_batch

def generate_shift_masks(mask_path, batch_size):
    mask = sio.loadmat(mask_path + '/mask_3d_shift.mat')
    mask_3d_shift = mask['mask_3d_shift']
    mask_3d_shift = np.transpose(mask_3d_shift, [2, 0, 1])
    mask_3d_shift = torch.from_numpy(mask_3d_shift)
    mask_3d_shift = mask_3d_shift[:16, :, :286]
    [nC, H, W] = mask_3d_shift.shape
    Phi_batch = mask_3d_shift.expand([batch_size, nC, H, W]).cuda().float()
    Phi_s_batch = torch.sum(Phi_batch**2,1)
    Phi_s_batch[Phi_s_batch==0] = 1
    # print(Phi_batch.shape, Phi_s_batch.shape)
    return Phi_batch, Phi_s_batch

def LoadTraining(base_path, num_frames=3, num_channels=16, num_samples=230, crop_size=(400, 500), save_dir=None):
    # 获取HAHSI文件夹下的所有子文件夹
    sub_folders = sorted(
        [os.path.join(base_path, f) for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))],
        key=natural_sort_key)

    # 初始化存储列表
    data_list = []

    # 如果指定了保存目录，则创建该目录
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 遍历每个子文件夹
    for sub_folder in sub_folders:
        # 获取当前子文件夹中的所有Cam-*文件夹
        cam_folders = sorted([os.path.join(sub_folder, f) for f in os.listdir(sub_folder) if f.startswith('Cam-')],
                             key=natural_sort_key)

        # 检查通道文件夹数量是否足够
        if len(cam_folders) < num_channels:
            print(
                f"Not enough channel folders in {sub_folder}. Expected at least {num_channels}, found {len(cam_folders)}. Skipping...")
            continue

        # 只取前num_channels个通道文件夹
        cam_folders = cam_folders[:num_channels]

        # 获取所有通道的指定数量的PGM文件路径
        pgm_files_all_channels = []
        n = 100  # 想要获取每个通道的PGM文件数

        for channel_folder in cam_folders:
            # 获取当前通道的所有PGM文件
            pgm_files = sorted(
                [os.path.join(channel_folder, f) for f in os.listdir(channel_folder) if f.endswith('.pgm')],
                key=natural_sort_key)

            # 只取前n个PGM文件
            pgm_files = pgm_files[:n]

            pgm_files_all_channels.append(pgm_files)

        # 检查所有通道的帧数是否一致
        frame_counts = [len(files) for files in pgm_files_all_channels]
        if len(set(frame_counts)) != 1:
            print(f"Frame counts mismatch in {sub_folder}. Skipping...")
            continue

        # 读取连续帧和连续通道
        total_frames = len(pgm_files)
        for start_frame in range(0, total_frames, 3):  # total_frames - num_frames + 1):
            # 初始化一个数组来存储 [N, B, H, W]
            frames_data = np.zeros((num_frames, num_channels, crop_size[0], crop_size[1]), dtype=np.float32)

            # 遍历通道
            for channel in range(num_channels):
                # 遍历帧
                for frame_idx in range(num_frames):
                    frame_path = pgm_files_all_channels[channel][start_frame + frame_idx]
                    frame = imageio.imread(frame_path)  # 使用 imageio.v2.imread

                    # 裁剪图像为固定大小 (400x400)
                    frame_cropped = frame# resize(frame, crop_size, preserve_range=True)  # 使用 skimage.transform.resize
                    frame_cropped = frame_cropped.astype(np.float32)  # 转换为 float32

                    # 归一化到 [0, 1]
                    frame_normalized = frame_cropped / np.max(frame_cropped)  # 160000
                    frames_data[frame_idx, channel, :, :] = frame_normalized  # 存储到 [N, B, H, W]
                    """
                    # 如果需要保存裁剪后的图像
                    if save_dir:
                        save_path = os.path.join(save_dir,
                                                 f"sample_{len(data_list)}_frame_{frame_idx}_channel_{channel}.png")
                        imageio.imwrite(save_path, (frame_normalized * 255).astype(np.uint8))  # 保存为 PNG 文件
                    """
            # 将数据添加到列表中
            #frames_data=frames_data.transpose(0, 2, 3, 1)
            data_list.append(frames_data)
            print('train data {} is loaded.'.format(len(data_list)))

            # 如果已经读取了足够的样本，则返回
            #if len(data_list) >= num_samples:
            #    return np.array(data_list)  # Shape: [M, N, B, H, W]

    return np.array(data_list)  # Shape: [M, N, B, H, W]


def LoadTest(base_path, num_frames=3, num_channels=16, num_samples=10, crop_size=(256, 256), save_dir=None):
    # 获取HAHSI文件夹下的所有子文件夹
    sub_folders = sorted(
        [os.path.join(base_path, f) for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))],
        key=natural_sort_key)

    # 初始化存储列表
    data_list = []

    # 如果指定了保存目录，则创建该目录
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 遍历每个子文件夹
    for sub_folder in sub_folders:
        # 获取当前子文件夹中的所有Cam-*文件夹
        cam_folders = sorted([os.path.join(sub_folder, f) for f in os.listdir(sub_folder) if f.startswith('Cam-')],
                             key=natural_sort_key)

        # 检查通道文件夹数量是否足够
        if len(cam_folders) < num_channels:
            print(
                f"Not enough channel folders in {sub_folder}. Expected at least {num_channels}, found {len(cam_folders)}. Skipping...")
            continue

        # 只取前num_channels个通道文件夹
        cam_folders = cam_folders[:num_channels]

        # 获取所有通道的指定数量的PGM文件路径
        pgm_files_all_channels = []
        n = 100  # 想要获取每个通道的PGM文件数

        for channel_folder in cam_folders:
            # 获取当前通道的所有PGM文件
            pgm_files = sorted(
                [os.path.join(channel_folder, f) for f in os.listdir(channel_folder) if f.endswith('.pgm')],
                key=natural_sort_key)

            # 只取前n个PGM文件
            pgm_files = pgm_files[:n]

            pgm_files_all_channels.append(pgm_files)

        # 检查所有通道的帧数是否一致
        frame_counts = [len(files) for files in pgm_files_all_channels]
        if len(set(frame_counts)) != 1:
            print(f"Frame counts mismatch in {sub_folder}. Skipping...")
            continue

        # 读取连续帧和连续通道
        total_frames = len(pgm_files)
        for start_frame in range(0, total_frames, 3):  # total_frames - num_frames + 1):
            # 初始化一个数组来存储 [N, B, H, W]
            frames_data = np.zeros((num_frames, num_channels, crop_size[0], crop_size[1]), dtype=np.float32)

            # 遍历通道
            for channel in range(num_channels):
                # 遍历帧
                for frame_idx in range(num_frames):
                    frame_path = pgm_files_all_channels[channel][start_frame + frame_idx]
                    frame = imageio.imread(frame_path)  # 使用 imageio.v2.imread

                    # 裁剪图像为固定大小 (400x400)
                    frame_cropped = frame  # resize(frame, crop_size, preserve_range=True)  # 使用 skimage.transform.resize
                    frame_cropped = frame_cropped.astype(np.float32)  # 转换为 float32

                    # 归一化到 [0, 1]
                    frame_normalized = frame_cropped / np.max(frame_cropped)  # 160000
                    frames_data[frame_idx, channel, :, :] = frame_normalized  # 存储到 [N, B, H, W]
                    """
                    # 如果需要保存裁剪后的图像
                    if save_dir:
                        save_path = os.path.join(save_dir,
                                                 f"sample_{len(data_list)}_frame_{frame_idx}_channel_{channel}.png")
                        imageio.imwrite(save_path, (frame_normalized * 255).astype(np.uint8))  # 保存为 PNG 文件
                    """
            # 将数据添加到列表中
            data_list.append(frames_data)
            print('test data {} is loaded.'.format(len(data_list)))

            # 如果已经读取了足够的样本，则返回
            #if len(data_list) >= num_samples:
            #    return np.array(data_list)  # Shape: [M, N, B, H, W]

    return np.array(data_list)  # Shape: [M, N, B, H, W]

def LoadMeasurement(path_test_meas):
    img = sio.loadmat(path_test_meas)['simulation_test']
    test_data = img
    test_data = torch.from_numpy(test_data)
    return test_data

# We find that this calculation method is more close to DGSMP's.
def torch_psnr(img, ref):  # input [28,256,256]
    img = (img*256).round()
    ref = (ref*256).round()
    nC = img.shape[0]
    psnr = 0
    for i in range(nC):
        mse = torch.mean((img[i, :, :] - ref[i, :, :]) ** 2)
        psnr += 10 * torch.log10((255*255)/mse)
    return psnr / nC

def torch_ssim(img, ref):  # input [28,256,256]
    return ssim(torch.unsqueeze(img, 0), torch.unsqueeze(ref, 0))

def time2file_name(time):
    year = time[0:4]
    month = time[5:7]
    day = time[8:10]
    hour = time[11:13]
    minute = time[14:16]
    second = time[17:19]
    time_filename = year + '_' + month + '_' + day + '_' + hour + '_' + minute + '_' + second
    return time_filename

def shuffle_crop(train_data, batch_size, crop_size=256, argument=True):
    """
    对输入数据进行随机裁剪和数据增强。

    参数:
        train_data (np.ndarray): 输入数据，形状为 [B, N, C, H, W]。
        batch_size (int): 批次大小。
        crop_size (int): 裁剪大小，默认为 256。
        argument (bool): 是否进行数据增强，默认为 True。

    返回:
        gt_batch (torch.Tensor): 输出数据，形状为 [B, N, C, crop_size, crop_size]。
    """
    B, N, C, H, W = train_data.shape

    if argument:
        gt_batch = []
        half_batch = batch_size // 2
        index = np.random.choice(range(len(train_data)), half_batch)

        # 前 half_batch 部分：按顺序选择样本并进行裁剪和增强
        for i in range(half_batch):
            sample = train_data[index[i]]  # 按顺序选择样本，避免超出范围
            processed_sample = np.zeros((N, C, crop_size, crop_size), dtype=np.float32)

            # 为每帧生成相同的随机裁剪位置
            x_index = np.random.randint(0, H - crop_size)
            y_index = np.random.randint(0, W - crop_size)

            # 对每帧进行同步裁剪
            for j in range(N):
                processed_sample[j] = sample[j, :, x_index:x_index + crop_size, y_index:y_index + crop_size]

            # 将裁剪后的样本添加到批次中
            gt_batch.append(processed_sample)

        # 后 batch_size - half_batch 部分：随机选择 4 个样本进行裁剪和拼接增强
        for i in range(batch_size - half_batch):
            # 随机选择 4 个样本
            indices = np.random.choice(range(B), 4, replace=False)
            samples = [train_data[idx] for idx in indices]  # 4 个 [N, C, H, W] 样本

            # 对每个样本进行裁剪
            processed_samples = []
            x_index = np.random.randint(0, H - crop_size)
            y_index = np.random.randint(0, W - crop_size)
            for sample in samples:
                processed_sample = np.zeros((N, C, crop_size, crop_size), dtype=np.float32)
                for j in range(N):
                    processed_sample[j] = sample[j, :, x_index:x_index + crop_size, y_index:y_index + crop_size]
                processed_samples.append(processed_sample)

            # 将裁剪后的 4 个样本输入 arguement_2 进行拼接增强
            combined_sample = np.zeros((N, C, crop_size, crop_size), dtype=np.float32)
            for j in range(N):
                x1 = torch.from_numpy(processed_samples[0][j]).float().cuda()
                x2 = torch.from_numpy(processed_samples[1][j]).float().cuda()
                x3 = torch.from_numpy(processed_samples[2][j]).float().cuda()
                x4 = torch.from_numpy(processed_samples[3][j]).float().cuda()
                combined_sample[j] = arguement_2(x1, x2, x3, x4).cpu().numpy()

            # 将拼接后的样本添加到批次中
            gt_batch.append(combined_sample)

        # 转换为 Tensor
        gt_batch = torch.from_numpy(np.array(gt_batch)).float().cuda()  # 形状为 [B, N, C, crop_size, crop_size]

        # 对前 half_batch 部分进行 arguement_1 增强
        for i in range(half_batch):
            for j in range(N):
                gt_batch[i, j] = arguement_1(gt_batch[i, j])

        return gt_batch

    else:
        # 如果不进行数据增强，直接随机裁剪
        index = np.random.choice(range(B), batch_size, replace=False)
        gt_batch = np.zeros((batch_size, N, C, crop_size, crop_size), dtype=np.float32)

        for i in range(batch_size):
            sample = train_data[index[i]]  # 形状为 [N, C, H, W]

            # 为每帧生成相同的随机裁剪位置
            x_index = np.random.randint(0, H - crop_size)
            y_index = np.random.randint(0, W - crop_size)

            # 对每帧进行同步裁剪
            for j in range(N):
                gt_batch[i, j] = sample[j, :, x_index:x_index + crop_size, y_index:y_index + crop_size]

        # 转换为 Tensor
        gt_batch = torch.from_numpy(gt_batch).float().cuda()  # 形状为 [B, N, C, crop_size, crop_size]
        return gt_batch

def arguement_1(x):
    """
    对输入数据进行随机旋转和翻转。

    参数:
        x (torch.Tensor): 输入数据，形状为 [C, H, W]。

    返回:
        x (torch.Tensor): 增强后的数据，形状为 [C, H, W]。
    """
    rotTimes = random.randint(0, 3)
    vFlip = random.randint(0, 1)
    hFlip = random.randint(0, 1)
    # Random rotation
    for j in range(rotTimes):
        x = torch.rot90(x, dims=(1, 2))
    # Random vertical Flip
    for j in range(vFlip):
        x = torch.flip(x, dims=(2,))
    # Random horizontal Flip
    for j in range(hFlip):
        x = torch.flip(x, dims=(1,))
    return x

def arguement_2(x1, x2, x3, x4):
    """
    对输入数据进行拼接增强。

    参数:
        x1 (torch.Tensor): 输入数据，形状为 [C, H, W]。
        x2 (torch.Tensor): 输入数据，形状为 [C, H, W]。
        x3 (torch.Tensor): 输入数据，形状为 [C, H, W]。
        x4 (torch.Tensor): 输入数据，形状为 [C, H, W]。

    返回:
        output_img (torch.Tensor): 拼接后的数据，形状为 [C, H, W]。
    """
    c, h, w = x1.shape
    divid_point_h = h // 2
    divid_point_w = w // 2

    # 从每个输入帧中提取对应的子块
    sub_block_1 = x1[:, :divid_point_h, :divid_point_w]  # x1 的左上
    sub_block_2 = x2[:, :divid_point_h, divid_point_w:]  # x2 的右上
    sub_block_3 = x3[:, divid_point_h:, :divid_point_w]  # x3 的左下
    sub_block_4 = x4[:, divid_point_h:, divid_point_w:]  # x4 的右下

    # 将子块拼接回原大小
    output_img = torch.zeros_like(x1)
    output_img[:, :divid_point_h, :divid_point_w] = sub_block_1
    output_img[:, :divid_point_h, divid_point_w:] = sub_block_2
    output_img[:, divid_point_h:, :divid_point_w] = sub_block_3
    output_img[:, divid_point_h:, divid_point_w:] = sub_block_4

    return output_img

def gen_meas_torch(data_batch, mask3d_batch, Y2H=True, mul_mask=False):
    batch_size, nf, nC, row, col = data_batch.shape
    meas_all_frames = []

    for f in range(nf):
        # 逐帧处理
        data_frame = data_batch[:, f, :, :, :]  # 取出第 f 帧 [batch_size, nC, row, col]
        temp = shift(mask3d_batch * data_frame, 2)  # 对当前帧进行平移操作
        meas = torch.sum(temp, 1)  # 在通道维度上求和 [batch_size, row, col + (nC - 1) * step]

        if Y2H:
            meas = meas / nC * 2  # 归一化
            H = shift_back(meas)  # 反向平移 [batch_size, nC, row, col]
            if mul_mask:
                HM = torch.mul(H, mask3d_batch)  # 与掩码相乘
                meas_all_frames.append(HM)
            else:
                meas_all_frames.append(H)
        else:
            meas_all_frames.append(meas)

    # 将所有帧的结果堆叠在一起
    output = torch.stack(meas_all_frames, dim=1)  # [batch_size, nf, ...]
    return output

def shift(inputs, step=2):
    [bs, nC, row, col] = inputs.shape
    output = torch.zeros(bs, nC, row, col + (nC - 1) * step).cuda().float()
    for i in range(nC):
        output[:, i, :, step * i:step * i + col] = inputs[:, i, :, :]
    return output

def shift_back(inputs, step=2):  # input [bs,256,310]  output [bs, 28, 256, 256]
    [bs, row, col] = inputs.shape
    nC = 28
    output = torch.zeros(bs, nC, row, col - (nC - 1) * step).cuda().float()
    for i in range(nC):
        output[:, i, :, :] = inputs[:, :, step * i:step * i + col - (nC - 1) * step]
    return output

def gen_log(model_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")

    log_file = model_path + '/log.txt'
    fh = logging.FileHandler(log_file, mode='a')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def init_mask(mask_path, mask_type, batch_size):
    mask3d_batch = generate_masks(mask_path, batch_size)
    if mask_type == 'Phi':
        shift_mask3d_batch = shift(mask3d_batch)
        input_mask = shift_mask3d_batch
    elif mask_type == 'Phi_PhiPhiT':
        Phi_batch, Phi_s_batch = generate_shift_masks(mask_path, batch_size)
        input_mask = (Phi_batch, Phi_s_batch)
    elif mask_type == 'Mask':
        input_mask = mask3d_batch
    elif mask_type == None:
        input_mask = None
    return mask3d_batch, input_mask

def init_meas(gt, mask, input_setting):
    if input_setting == 'H':
        input_meas = gen_meas_torch(gt, mask, Y2H=True, mul_mask=False)
    elif input_setting == 'HM':
        input_meas = gen_meas_torch(gt, mask, Y2H=True, mul_mask=True)
    elif input_setting == 'Y':
        input_meas = gen_meas_torch(gt, mask, Y2H=False, mul_mask=True)
    return input_meas

def checkpoint(model, epoch, model_path, logger):
    model_out_path = model_path + "/model_epoch_{}.pth".format(epoch)
    torch.save(model.state_dict(), model_out_path)
    logger.info("Checkpoint saved to {}".format(model_out_path))

def seed_everything(
    seed = 3407
):
    """Set random seed.
    Args:
        seed (int): Seed to be used, default seed 3407, from the paper
        Torch. manual_seed (3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision[J]. arXiv preprint arXiv:2109.08203, 2021.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
        rank_shift (bool): Whether to add rank number to the random seed to
            have different random seed in different threads. Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
