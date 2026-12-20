# 242. 有效的字母异位词

[力扣中国站原题](https://leetcode.cn/problems/valid-anagram/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/valid-anagram/submissions/764040168/)已核对 56/56 个用例。运行时间 6 ms，击败 **95.13%**，内存 19.2 MB，击败 59.71%。 [查看同语言对比](../../官方判题.md)

判断两个字符串包含的各个字符及其出现次数是否完全一致。

## 比较两份字符频数表

长度不同时立即失败，否则分别统计各个字符的频数，再比较两份频数表。

## 为什么成立

重排字符不会改变出现次数，频数相同时也一定能够按目标顺序依次选取足够的字符。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def isAnagram(self, s, t):
        return len(s) == len(t) and Counter(s) == Counter(t)
```

时间为 期望 O(n)，辅助空间为 O(σ)。

## 边界与验证

两个字符串原本相同也满足本题条件。字典计数可以支持 Unicode，σ 是不同字符的数量。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
