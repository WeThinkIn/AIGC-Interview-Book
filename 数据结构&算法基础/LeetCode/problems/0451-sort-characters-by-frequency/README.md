# 451. 根据字符出现频率排序

[力扣中国站原题](https://leetcode.cn/problems/sort-characters-by-frequency/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/sort-characters-by-frequency/submissions/764050091/)已核对 33/33 个用例。运行时间 5 ms，击败 **90.93%**，内存 20.1 MB，击败 43.91%。 [查看同语言对比](../../官方判题.md)

重排字符串，使出现次数多的字符排在前面，每种字符连续出现。

## 先统计字符频率，再按频率整段拼接

先用计数表统计每个字符的次数，再对不同字符按次数降序排列，按次数重复各字符并一次拼接。

## 为什么成立

每个字符只形成一个长度等于其次数的连续块，块长非递增且字符总数保持不变。σ 是不同字符数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def frequencySort(self, s):
        return "".join(ch * freq for ch, freq in Counter(s).most_common())
```

时间为 O(n+σ log σ)，辅助空间为 O(n) 含拼接缓冲。

## 边界与验证

次数相同的字符块可以交换位置，但同一种字符仍应聚在一起。大小写字母需要分别统计。

本地通过 3 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 桶排序 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
