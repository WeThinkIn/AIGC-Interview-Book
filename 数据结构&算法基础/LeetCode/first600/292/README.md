# 292. Nim 游戏

简单 · 算法 · [原题](https://leetcode.cn/problems/nim-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../291/README.md) · [下一题](../293/README.md)

从一堆石子中轮流取走一至三颗，拿到最后一颗者胜。判断先手是否有必胜策略。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/nim-game/submissions/764043747/) | 60/60 | 0 ms | 100.00% | 19.2 MB | 19.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把四的倍数留给对手

先手若能把石子数变为四的倍数，此后每轮都补足对手拿走的数量，使两人合计拿走四颗。

### 为什么成立

剩零颗时轮到的人已经失败。四的倍数只能走到非倍数，而非倍数都能一步回到更小的四的倍数，由此归纳得到全部必败态。

时间复杂度为 `O(1)`，辅助空间为 `O(1)`。

### 边界条件

石子数只有一至三颗时可以直接取完，四颗时先手必败。

### Python 3

```python
class Solution:
    def canWinNim(self, n):
        return n % 4 != 0
```

## C++ 与 Java 的实现细节

四的倍数是必败状态。每轮让两人的取石数之和为四即可把对手送回必败状态。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    bool canWinNim(int n) {
        return n % 4 != 0;
    }
};
```

### Java

```java
class Solution {
    public boolean canWinNim(int n) {
        return n % 4 != 0;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
