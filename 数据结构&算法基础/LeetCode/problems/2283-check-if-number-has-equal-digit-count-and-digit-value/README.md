# 2283. 判断一个数的数字计数是否等于数位的值

[力扣中国站原题](https://leetcode.cn/problems/check-if-number-has-equal-digit-count-and-digit-value/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

判断数字串每个位置写下的值，是否等于该下标所表示的数字在整串中的出现次数。

## 按下标核对数字的实际频次

统计数字字符的频数，再从下标零开始，逐项比较该下标对应的频数与当前位置字符转成的数值。

## 为什么成立

每个位置恰好对应一个必须满足的等式。一次频数统计为所有等式提供真实计数，逐个检查即可确定是否全部成立。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def digitCount(self, num):
        freq = Counter(num)
        return all(freq[str(i)] == int(c) for i, c in enumerate(num))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

串长最多十位，每个下标只对应一个数字字符。未出现的数字计数为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
