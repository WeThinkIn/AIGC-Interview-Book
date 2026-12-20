# 135. 分发糖果

困难 · 算法 · [原题](https://leetcode.cn/problems/candy/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../134/README.md) · [下一题](../136/README.md)

每个孩子至少一颗糖，较高分者比相邻低分者多拿糖，求所需总量的最小值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/candy/submissions/764037958/) | 1006/1006 | 32 ms | 98.63% | 25.5 MB | 36.82% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用连续升降长度计算最少糖果

上升时逐人加一，记录到达峰顶前的上升边数。下降段每多一条边，就把该段扩成从大到小的连续整数。若下降长度超过峰顶原有的上升长度，峰顶还要再加一。

### 为什么成立

严格下降 d 步的峰后部分至少需要 d 到 1 颗，较长度 d−1 时恰好多 d 颗。峰顶至少是两侧严格坡长较大值再加一，额外增量正好由比较得到。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

相邻同分无需比较糖果个数，此时应将两边计数和此前的峰值一起清零。

### Python 3

```python
class Solution:
    def candy(self, ratings):
        total = 1
        up = down = peak = 0
        for i in range(1, len(ratings)):
            if ratings[i] > ratings[i - 1]:
                up += 1
                peak = up
                down = 0
                total += up + 1
            elif ratings[i] == ratings[i - 1]:
                up = down = peak = 0
                total += 1
            else:
                up = 0
                down += 1
                total += down + (down > peak)
        return total
```

## C++ 与 Java 的实现细节

上坡时新孩子按连续上坡长度递增。下坡时补足下降段所需糖果，只有下坡长度超过旧上坡长度才额外抬高峰值。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int candy(vector<int>& ratings) {
        int total = 1, up = 0, down = 0, peak = 0;
        for (int i = 1; i < ratings.size(); i++) {
            if (ratings[i] >= ratings[i - 1]) {
                up = ratings[i] == ratings[i - 1] ? 0 : up + 1;
                peak = up;
                down = 0;
                total += up + 1;
            } else {
                up = 0;
                down++;
                total += down;
                if (down > peak) total++;
            }
        }
        return total;
    }
};
```

### Java

```java
class Solution {
    public int candy(int[] ratings) {
        int total = 1, up = 0, down = 0, peak = 0;
        for (int i = 1; i < ratings.length; i++) {
            if (ratings[i] >= ratings[i - 1]) {
                up = ratings[i] == ratings[i - 1] ? 0 : up + 1;
                peak = up;
                down = 0;
                total += up + 1;
            } else {
                up = 0;
                down++;
                total += down;
                if (down > peak)
                    total++;
            }
        }
        return total;
    }
}
```

## 本地复核

Python 3 通过 2 + 829 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
