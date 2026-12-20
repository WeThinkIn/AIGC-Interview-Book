# 609. 在系统中查找重复文件

[力扣中国站原题](https://leetcode.cn/problems/find-duplicate-file-in-system/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/find-duplicate-file-in-system/submissions/764149419/)已核对 162/162 个用例。运行时间 19 ms，击败 **78.95%**，内存 26.2 MB，击败 15.79%。 [查看同语言对比](../../官方判题.md)

给出目录、文件名和文件内容，列出全部内容相同且至少有两个文件的路径组。

## 按文件内容分组，保留存在副本的路径

每行先读目录名，再按括号分出文件名与内容。内容作为字典键，完整路径加入同一列表，最后过滤长度小于二的组。

## 为什么成立

字典键按完整字符串判等。两个文件进入同一组恰好等价于其内容相同。L 是输入总长度，P 是展开各条路径的总长度。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def findDuplicate(self, paths):
        files = defaultdict(list)
        for entry in paths:
            folder, *parts = entry.split()
            for item in parts:
                name, _, content = item.partition("(")
                files[content[:-1]].append(folder + "/" + name)
        return [group for group in files.values() if len(group) > 1]
```

时间为 期望 O(L+P)，辅助空间为 O(L+P)。

## 边界与验证

不同目录可以有同名文件，分组时不能只看文件名。判题允许任意排列组以及组内路径。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
