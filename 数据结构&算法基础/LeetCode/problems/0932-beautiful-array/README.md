# 932. 漂亮数组

[力扣中国站原题](https://leetcode.cn/problems/beautiful-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

构造一到 n 的排列，使任意两个位置之间都不存在值等于两个端点平均数的元素。

## 用奇偶分组递推构造漂亮数组

从只有一的数组出发，把现有排列分别映射成奇数序列和偶数序列，先奇后偶拼接，跳过大于 n 的数字，直到收齐全部数字。

## 为什么成立

相同组内的仿射变换保持等差关系，已有的合法性仍成立。跨组端点和为奇数，不可能等于中间某个整数的两倍。每轮覆盖范围翻倍，所以总工作量为线性。

## Python 3 实现

```python
class Solution:
    def beautifulArray(self, n):
        arr = [1]
        while len(arr) < n:
            arr = [2 * x - 1 for x in arr if 2 * x - 1 <= n] + [
                2 * x for x in arr if 2 * x <= n
            ]
        return arr
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

每轮奇数组、偶数组都必须由上一轮的完整数组产生。删掉超出上限的元素不会创造新的违规三元组。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
