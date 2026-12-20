# 869. 重新排序得到 2 的幂

[力扣中国站原题](https://leetcode.cn/problems/reordered-power-of-2/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断能否重排正整数的数位得到二的幂且没有前导零。

## 比较十进制数位的多重集合

排序原数的数字字符，再与题目范围内各个二的幂的排序结果比较。

## 为什么成立

两个十进制表示能够通过重排互相得到，当且仅当每种数位的出现次数完全相同。直接选标准的幂次十进制表示也排除了前导零。

## Python 3 实现

```python
class Solution:
    def reorderedPowerOf2(self, n):
        key = sorted(str(n))
        return any(sorted(str(1 << i)) == key for i in range(30))
```

时间为 O(30d log d)，d 最多十位，辅助空间为 O(d)。

## 边界与验证

十亿以下最多九位，十亿本身的重排在无前导零时只有自身。枚举二的零次到二十九次方已足够。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 计数 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
