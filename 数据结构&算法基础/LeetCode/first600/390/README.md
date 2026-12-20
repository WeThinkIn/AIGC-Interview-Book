# 390. 消除游戏

中等 · 算法 · [原题](https://leetcode.cn/problems/elimination-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../389/README.md) · [下一题](../391/README.md)

从一到 n 开始，交替从左右端每隔一个删除一个，求最后剩下的数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/elimination-game/submissions/764047214/) | 3377/3377 | 3 ms | 72.16% | 19 MB | 92.78% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 跟踪等差序列首项与间距

用首项、公差、元素个数和当前方向描述剩余序列。每轮数量减半、公差加倍，若从左开始或当前数量为奇数，首项向右移动一个原公差。

### 为什么成立

保留下来的数总是原序列中每隔两项的一组。左删时首项必被删除，右删时只有奇数长度会删到首项，因此四个量足以更新整轮。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

首项的推进量使用更新前的公差。输入只有一个元素时不做任何删除。

### Python 3

```python
class Solution:
    def lastRemaining(self, n):
        head = step = 1
        left = True
        while n > 1:
            if left or n & 1:
                head += step
            n //= 2
            step *= 2
            left = not left
        return head
```

## C++ 与 Java 的实现细节

剩余数字始终是等差数列。正向删除必然推进首项，反向删除只在项数为奇数时推进。每轮步长翻倍，剩余项数折半。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int lastRemaining(int n) {
        int first = 1, step = 1;
        bool forward = true;
        while (n > 1) {
            if (forward || n % 2 == 1) first += step;
            forward = !forward;
            step *= 2;
            n /= 2;
        }
        return first;
    }
};
```

### Java

```java
class Solution {
    public int lastRemaining(int n) {
        int first = 1, step = 1;
        boolean forward = true;
        while (n > 1) {
            if (forward || n % 2 == 1) first += step;
            forward = !forward;
            step *= 2;
            n /= 2;
        }
        return first;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
