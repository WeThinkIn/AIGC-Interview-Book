# 771. 宝石与石头

[力扣中国站原题](https://leetcode.cn/problems/jewels-and-stones/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

统计已有字符序列中有多少个字符属于指定集合。

## 按字符集合筛选

先把指定字符放入集合，再逐项检查输入序列中的字符并对命中次数求和。

## 为什么成立

每个位置独立贡献一次真假结果，只有属于指定集合的位置贡献一，相加正好得到题目要求的总数。

## Python 3 实现

```python
class Solution:
    def numJewelsInStones(self, jewels, stones):
        special = set(jewels)
        return sum(c in special for c in stones)
```

时间为 O(m+n) 期望，辅助空间为 O(m)。

## 边界与验证

相同字符重复出现时需要多次计数，大小写也要区分。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
