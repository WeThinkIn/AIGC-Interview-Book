# 470. 用 Rand7() 实现 Rand10()

[力扣中国站原题](https://leetcode.cn/problems/implement-rand10-using-rand7/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/implement-rand10-using-rand7/submissions/764051165/)已核对 12/12 个用例。运行时间 150 ms，击败 **82.41%**，内存 21.1 MB，击败 81.93%。 [查看同语言对比](../../官方判题.md)

只使用均匀返回一到七的 rand7，构造均匀返回一到十的函数。

## 回收拒绝采样剩余的等概率状态

两次调用得到 49 个等概率状态，前 40 个直接映射。剩余 9 个状态再接一次调用得到 63 种，取其中 60 种。最后 3 个状态再扩成 21 种，取其中 20 种。

## 为什么成立

每次接受的状态数量都能被十整除，所以取余后十个结果等概率。一轮只在最后剩一个状态时重来，平均约调用 2.19 次 rand7。

## Python 3 实现

```python
class Solution:
    def rand10(self):
        while True:
            x = (rand7() - 1) * 7 + rand7() - 1
            if x < 40:
                return x % 10 + 1
            x = (x - 40) * 7 + rand7() - 1
            if x < 60:
                return x % 10 + 1
            x = (x - 60) * 7 + rand7() - 1
            if x < 20:
                return x % 10 + 1
```

时间为 期望 O(1)，辅助空间为 O(1)。

## 边界与验证

三轮扩展都从零开始编号。题面给出的 n 表示判题程序会调用多少次，不能把它当作 rand10 的参数。

本地通过 3 组公开输入和 5 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 拒绝采样 · 概率与统计 · 随机化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
