# 70. 爬楼梯

[力扣中国站原题](https://leetcode.cn/problems/climbing-stairs/) · 简单 · 动态规划 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/climbing-stairs/submissions/764025945/)已核对 45/45 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 98.92%。 [查看同语言对比](../../官方判题.md)

每次可上一级或两级，求到达第 `n` 级的不同走法数。不同顺序分别计数，题目给出 `1 ≤ n ≤ 45`。

## 按最后一步拆分，只保留两个状态

令 `f(i)` 表示恰好到达第 `i` 级的走法数。最后一步走 1 级，前面的路径停在 `i-1`。最后一步走 2 级，前面的路径停在 `i-2`。因此 `f(i) = f(i-1) + f(i-2)`。

把停在起点的空走法计为一次，得到 `f(0)=1`、`f(1)=1`。爬到第 4 级，两个状态依次变为 `(1,2)`、`(2,3)`、`(3,5)`。

## 为什么成立

每条合法路径有且只有一个最后步长，两种集合互不相交且覆盖所有答案。每次更新只读取上两项，滚动覆盖后保留的恰好是下一次所需的两个状态。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

```python
class Solution:
    def climbStairs(self, n: int) -> int:
        previous, current = 1, 1
        for _ in range(n - 1):
            previous, current = current, previous + current
        return current
```

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

题目值域内只需常数个机器字。若把上限扩大，可利用 `f(n)=F(n+1)`，用斐波那契快速倍增把算术操作数降至 `O(log n)`。当整数很大时，乘法和加法成本随位数增长，不能把算术操作次数直接当作位复杂度。

可对照[另一种写法](alternative.py)，斐波那契快速倍增。 该版本的[官方记录](https://leetcode.cn/problems/climbing-stairs/submissions/764026573/)显示运行时间击败 100.00%，内存击败 97.84%。

## 对照实现 · 沿二进制位快速倍增

保留 F(p) 和 F(p+1)。由倍增公式 F(2p)=F(p)×(2F(p+1)−F(p))、F(2p+1)=F(p)²+F(p+1)²，可按下一位决定新下标是 2p 还是 2p+1。答案为 F(n+1)。在题目的整数范围内运行 O(log n) 轮，辅助空间 O(1)。

```python
class Solution:
    def climbStairs(self, n: int) -> int:
        # 处理完二进制前缀 p 后，a 和 b 分别为 F(p) 和 F(p+1)。
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            even = a * (2 * b - a)
            odd = a * a + b * b
            if (n >> i) & 1:
                a, b = odd, even + odd
            else:
                a, b = even, odd
        return b
```

## 边界与验证

将 `f(0)` 设为 0 会漏掉从起点直接跨两级的路径。测试枚举所有 45 个合法输入，固定两步跳的次数 `t` 后，用组合数 `C(n−t,t)` 独立求和。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025945](https://leetcode.cn/problems/climbing-stairs/submissions/764025945/) 的运行时间击败 100.00%，内存击败 98.92%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../06_算法思想与AI应用高频考点.md#q-010)
