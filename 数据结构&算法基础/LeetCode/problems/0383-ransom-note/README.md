# 383. 赎金信

[力扣中国站原题](https://leetcode.cn/problems/ransom-note/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/ransom-note/submissions/764046782/)已核对 131/131 个用例。运行时间 1 ms，击败 **99.10%**，内存 19.2 MB，击败 98.12%。 [查看同语言对比](../../官方判题.md)

判断杂志中的字母是否足以拼出目标字符串，每个位置只能使用一次。

## 逐种核对二十六个小写字母的余量

枚举目标中出现过的字母，使用字符串的计数操作分别取得需求和供给，任一字母不足即可结束。

## 为什么成立

各字母只能满足同种需求，且不同字母间不争用位置。每种需求都不超过供给，等价于存在完整拼法。

## Python 3 实现

```python
class Solution:
    def canConstruct(self, ransomNote, magazine):
        return all(ransomNote.count(c) <= magazine.count(c) for c in set(ransomNote))
```

时间为 O(Σ(m+n))，题设 Σ 至多为 26，辅助空间为 O(Σ)。

## 边界与验证

同一字母可能需要多个副本。若字符种类不再有固定上界，可以改为一次扫描统计频数。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
