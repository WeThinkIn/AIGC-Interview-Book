# 388. 文件的最长绝对路径

[力扣中国站原题](https://leetcode.cn/problems/longest-absolute-file-path/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/longest-absolute-file-path/submissions/764047097/)已核对 26/26 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 31.73%。 [查看同语言对比](../../官方判题.md)

从带制表符缩进的文件系统描述中，求最长文件绝对路径的长度。

## 只保存每层目录前缀的长度

行首的制表符数就是所在深度。查表取出父目录前缀长度，加上文件名长度。如果当前是目录，更新下一层前缀并预留斜杠。

## 为什么成立

同一深度最近一次出现的目录是接下来该目录内部条目的父目录。进入新目录会覆盖相应层的长度，更深的旧长度只会在被重写后使用。

## Python 3 实现

```python
class Solution:
    def lengthLongestPath(self, input):
        prefix = [0]
        best = 0
        for line in input.split("\n"):
            name = line.lstrip("\t")
            depth = len(line) - len(name)
            length = prefix[depth] + len(name)
            if "." in name:
                best = max(best, length)
            elif len(prefix) == depth + 1:
                prefix.append(length + 1)
            else:
                prefix[depth + 1] = length + 1
        return best
```

时间为 O(n)，辅助空间为 O(n) 含分行，目录长度表 O(h)。

## 边界与验证

文件路径末尾没有分隔符。不要用 strip 删除名字中的空格，全是目录时返回零。

本地通过 3 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 深度优先搜索 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
