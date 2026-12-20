# 881. 救生艇

[力扣中国站原题](https://leetcode.cn/problems/boats-to-save-people/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每艘船最多坐两人且不能超过载重，求运完所有人所需的最少船数。

## 先给最重的人安排位置

按体重排序，最重的人必须占用一艘船。若能与最轻的人同乘就一起安排，否则让他独自乘坐。

## 为什么成立

最轻者也装不下时，最重者只能独乘。若装得下，可以把最轻者与最重者放在一起，两人原来的搭档若都存在，其体重和不超过原先最重者与搭档的总重，因此不增加船数。

## Python 3 实现

```python
class Solution:
    def numRescueBoats(self, people, limit):
        a = sorted(people)
        i, j = 0, len(a) - 1
        boats = 0
        while i <= j:
            if i < j and a[i] + a[j] <= limit:
                i += 1
            j -= 1
            boats += 1
        return boats
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

只剩一人时仍要计一艘船，而且不能让同一个人被两端重复选取。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
