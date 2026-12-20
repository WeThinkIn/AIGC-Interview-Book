# 386. 字典序排数

[力扣中国站原题](https://leetcode.cn/problems/lexicographical-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/lexicographical-numbers/submissions/764046976/)已核对 27/27 个用例。运行时间 11 ms，击败 **77.16%**，内存 22.4 MB，击败 88.27%。 [查看同语言对比](../../官方判题.md)

按字典序返回从一到 n 的全部整数。

## 用整数模拟十进制前缀树的先序后继

优先在当前数字后拼接零，不能下降时就尝试右移到下一个兄弟。若末位已为九或已到上界，就反复去掉末位回到父前缀。

## 为什么成立

按前缀树的先序访问时，某个前缀总先于所有扩展，相同前缀下按下一位从小到大展开。每条树边至多上下各走一次，所以总时间为线性。

## Python 3 实现

```python
class Solution:
    def lexicalOrder(self, n):
        out = []
        x = 1
        for _ in range(n):
            out.append(x)
            if x * 10 <= n:
                x *= 10
            else:
                while x % 10 == 9 or x >= n:
                    x //= 10
                x += 1
        return out
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

不能允许普通加一把末尾的九进位到另一条分支。循环只输出 n 次，无需为最终回退额外保存路径。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 字典树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
