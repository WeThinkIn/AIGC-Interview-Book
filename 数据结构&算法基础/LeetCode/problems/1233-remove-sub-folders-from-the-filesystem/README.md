# 1233. 删除子文件夹

[力扣中国站原题](https://leetcode.cn/problems/remove-sub-folders-from-the-filesystem/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

给定互异的目录路径，移除已经属于其他给定目录子目录的路径。

## 利用字典序将父目录与所有子目录排在一起

按字典序排序，依次检查当前路径是否以上一个保留路径加斜杠开头，是则跳过，否则保留。

## 为什么成立

父目录严格短于后代且是其前缀。允许字符中斜杠小于小写字母，因此所有后代紧跟在父目录之后，扫描时只需核对最后一个保留目录。

## Python 3 实现

```python
class Solution:
    def removeSubfolders(self, folder):
        folder.sort()
        ans = []
        for path in folder:
            if not ans or not path.startswith(ans[-1] + "/"):
                ans.append(path)
        return ans
```

时间为 O(nL log n)，辅助空间为 O(n+L)，含排序临时空间。

## 边界与验证

L 为最长路径长度。必须补上路径分隔符，避免把 /ab 错当成 /a 的子目录。

本地通过 3 组公开输入和 69 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 字典树 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
