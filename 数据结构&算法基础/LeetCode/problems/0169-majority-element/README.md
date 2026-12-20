# 169. 多数元素

[中国站原题](https://leetcode.cn/problems/majority-element/) · 技巧 · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/majority-element/submissions/764032463/)已核对 59/59 个用例。运行时间 10 ms，击败 **57.73%**，内存 21.2 MB，击败 69.25%。 [查看同语言对比](../../官方判题.md)

给定一个保证存在严格多数元素的数组，找出出现次数超过一半的值。

## 把不同值两两抵消

维护候选值和票数。票数为零时启用当前值作为候选，遇到相同值加一，遇到不同值减一。

## 为什么成立

一次减票等价于删除一对不同值。每删一对，严格多数元素最多少一个，总长度少两个，因此它仍在剩余集合中占严格多数。最终未被抵消的只能是该值。

## Python 3

```python
class Solution:
    def majorityElement(self, nums):
        votes = 0
        for x in nums:
            if votes == 0:
                candidate = x
            votes += 1 if x == candidate else -1
        return candidate
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 用频数表直接取最高频项

调用 Counter 统计频数，再从频数表中提取次数最高的一个元素。

超过半数的元素只能有一个，它的频数必然严格高于其余元素。

时间为 期望 O(n)，辅助空间为 O(u)。u 为不同元素数量。字典统计需要额外空间，常数空间场景下保留摩尔投票。

```python
from collections import Counter


class Solution:
    def majorityElement(self, nums):
        return Counter(nums).most_common(1)[0][0]
```

## 边界与验证

如果题目没有承诺存在多数，最终候选还需要第二次遍历确认出现次数。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 只出现一次的数字](../0136-single-number/README.md) · [下一题 · 颜色分类](../0075-sort-colors/README.md)
