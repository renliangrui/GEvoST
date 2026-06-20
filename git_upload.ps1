# ============================================================
# GEvoST GitHub 上传脚本 (PowerShell)
# 使用方法: 在 PowerShell 中运行此脚本，或逐段复制执行
# 仓库地址: https://github.com/renliangrui/GEvoST
# ============================================================

# ---------- 0. 切换到项目目录 ----------
Set-Location "C:\Users\RLR\Desktop\NCS_GEvoST\codes\For_github"


# ============================================================
# 【场景 A】首次上传（已完成，仅供参考，不要重复执行）
# ============================================================
<#
git init                                          # 初始化 git 仓库
git remote add origin https://github.com/renliangrui/GEvoST.git  # 绑定远程仓库
git add .                                         # 暂存所有文件
git commit -m "Initial commit"                    # 创建第一个提交
git branch -M main                                # 把分支命名为 main
git pull origin main --allow-unrelated-histories --no-edit  # 拉取远程（合并 README）
git push -u origin main                           # 推送到 GitHub
#>


# ============================================================
# 【场景 B】日常更新：修改了某些文件后同步到 GitHub
# ============================================================

# 第 1 步：查看哪些文件有变化
git status

# 第 2 步：暂存改动
#   方式一：暂存全部改动
git add .
#   方式二：只暂存指定文件（推荐，避免误提交）
# git add model_multi.py gevost_multi.py

# 第 3 步：提交，-m 后面写本次改了什么
git commit -m "描述本次修改内容"

# 第 4 步：推送到 GitHub
git push


# ============================================================
# 【场景 C】只上传新增的某个文件或文件夹（例如新增 notebook）
# ============================================================
<#
git add CosMX_Lung_Cancer/Tutorial_GEvoST_Lung5_1_Lung5_2.ipynb
git commit -m "add CosMX tutorial notebook"
git push
#>


# ============================================================
# 【场景 D】查看历史提交记录
# ============================================================
<#
git log --oneline          # 简洁格式，每条提交一行
git log --oneline -5       # 只看最近 5 条
#>


# ============================================================
# 注意事项
# ============================================================
<#
1. data/ 和 results/ 目录已在 .gitignore 中排除，不会被上传。
   h5ad / npz / pth 等大文件同样被排除。
   数据文件请上传到 Zenodo / figshare，在 README 中提供下载链接。

2. 每次 push 前建议先 git status 确认暂存内容正确。

3. 如果 push 时提示需要登录，Windows 会弹出凭据窗口，
   用 GitHub 用户名 + Personal Access Token（不是密码）登录。
   Token 在 GitHub → Settings → Developer settings → Personal access tokens 生成。
#>
