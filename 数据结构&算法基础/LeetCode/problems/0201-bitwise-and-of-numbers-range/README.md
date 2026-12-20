# 201. 数字范围按位与

[力扣中国站原题](https://leetcode.cn/problems/bitwise-and-of-numbers-range/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/bitwise-and-of-numbers-range/submissions/764042130/)已核对 8272/8272 个用例。运行时间 2 ms，击败 **80.47%**，内存 19.1 MB，击败 43.57%。 [查看同语言对比](../../官方判题.md)

求闭区间中所有整数的按位与。

## 从右端点逐次消去最低的一位 1

反复用右端点与其减一的结果做按位与，每次消去最低的一个 1，直到不再大于左端点。

## 为什么成立

左右端点最高不同位以下的后缀在区间内必然经过全零，按位与只能保留相同的高位前缀。右端点消去该不同位后首次不大于左端点，恰好剩下公共前缀。

## Python 3 实现

```python
class Solution:
    def rangeBitwiseAnd(self, left, right):
        while right > left:
            right &= right - 1
        return right
```

时间为 O(log(right+1))，辅助空间为 O(1)。

## 边界与验证

两端点相等时无需消位。左端点为零时结果自然归零。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
