# 70. 爬楼梯

简单 · 算法 · [原题](https://leetcode.cn/problems/climbing-stairs/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../69/README.md) · [下一题](../71/README.md)

每次可上一级或两级，求到达第 n 级的不同走法数。不同顺序分别计数，题目给出 1 ≤ n ≤ 45。

Python 3 推荐先看[基础解](main.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/climbing-stairs/submissions/764025945/) | 45/45 | 0 ms | 100.00% | 18.9 MB | 98.92% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/climbing-stairs/submissions/764026573/) | 45/45 | 0 ms | 100.00% | 18.9 MB | 97.84% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/climbing-stairs/submissions/764166278/) | 45/45 | 0 ms | 100.00% | 7.8 MB | 70.47% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/climbing-stairs/submissions/764166336/) | 45/45 | 0 ms | 100.00% | 41.5 MB | 49.04% |

</div>

## 按最后一步拆分，只保留两个状态

令 f(i) 表示恰好到达第 i 级的走法数。最后一步走 1 级，前面的路径停在 i-1。最后一步走 2 级，前面的路径停在 i-2。因此 f(i) = f(i-1) + f(i-2)。

把停在起点的空走法计为一次，得到 f(0)=1、f(1)=1。爬到第 4 级，两个状态依次变为 (1,2)、(2,3)、(3,5)。

### 为什么成立

每条合法路径有且只有一个最后步长，两种集合互不相交且覆盖所有答案。每次更新只读取上两项，滚动覆盖后保留的恰好是下一次所需的两个状态。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

题目值域内只需常数个机器字。若把上限扩大，可利用 f(n)=F(n+1)，用斐波那契快速倍增把算术操作数降至 O(log n)。当整数很大时，乘法和加法成本随位数增长，不能把算术操作次数直接当作位复杂度。

### 边界条件

将 f(0) 设为 0 会漏掉从起点直接跨两级的路径。测试枚举所有 45 个合法输入，固定两步跳的次数 t 后，用组合数 C(n−t,t) 独立求和。

### Python 3 · 基础解

```python
class Solution:
    def climbStairs(self, n: int) -> int:
        previous, current = 1, 1
        for _ in range(n - 1):
            previous, current = current, previous + current
        return current
```

## 沿二进制位快速倍增

保留 F(p) 和 F(p+1)。由倍增公式 F(2p)=F(p)×(2F(p+1)−F(p))、F(2p+1)=F(p)²+F(p+1)²，可按下一位决定新下标是 2p 还是 2p+1。答案为 F(n+1)。在题目的整数范围内运行 O(log n) 轮，辅助空间 O(1)。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

到达每一级的方案数只依赖前两级，两个变量即可滚动更新。零级按一种空走法计，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int climbStairs(int n) {
        int a = 1, b = 1;
        for (int i = 2; i <= n; i++) {
            int c = a + b;
            a = b;
            b = c;
        }
        return b;
    }
};
```

### Java

```java
class Solution {
    public int climbStairs(int n) {
        int a = 1, b = 1;
        for (int i = 2; i <= n; i++) {
            int c = a + b;
            a = b;
            b = c;
        }
        return b;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
