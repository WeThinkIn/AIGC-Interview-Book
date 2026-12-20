# 84. 柱状图中最大的矩形

困难 · 算法 · [原题](https://leetcode.cn/problems/largest-rectangle-in-histogram/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../83/README.md) · [下一题](../85/README.md)

在连续柱形图中选择一段相邻柱子，求能放入的最大矩形面积。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764030024/) | 99/99 | 207 ms | 11.77% | 29.8 MB | 95.73% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764031503/) | 99/99 | 68 ms | 99.98% | 29.7 MB | 97.29% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764170833/) | 99/99 | 9 ms | 95.99% | 79.8 MB | 49.90% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764170879/) | 99/99 | 7 ms | 98.57% | 72.1 MB | 99.03% |

</div>

## 弹栈时计算以当前柱高为下界的宽度

保持严格递增的柱高下标栈，以 −1 作为左哨兵。遇到不高于栈顶的柱子，就弹出并计算从新栈顶后一位到当前下标前一位的矩形。最后额外扫描一个高度零。

### 为什么成立

弹出时区间内每根柱都至少有被弹出的高度。若当前高度更低，右边界已确定。若相等，则由较新的同高柱继承更远的左边界，后面仍可算出同一高度的最大宽度。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

宽度是 i−stack[-1]−1。末尾的虚拟零用于处理单调递增的输入，不能在下轮把它当成真实数组下标访问。

### Python 3 · 基础解

```python
class Solution:
    def largestRectangleArea(self, heights):
        stack = [-1]
        best = 0
        for i in range(len(heights) + 1):
            h = heights[i] if i < len(heights) else 0
            while stack[-1] >= 0 and heights[stack[-1]] >= h:
                bar = stack.pop()
                best = max(best, heights[bar] * (i - stack[-1] - 1))
            stack.append(i)
        return best
```

## 同高柱只保留最早的可用起点

栈中保存矩形最早起点和高度。遇到更矮的柱子时，弹出较高候选并计算它们能达到的面积，当前高度可以继承最早的起点。高度相同则沿用已有记录。

候选从入栈到出栈经过的柱子都不低于该高度。第一个更低的柱子确定右边界，未弹出的候选统一延伸到数组末尾。

时间为 O(n)，辅助空间为 O(n)。相同高度再次出现时，最早起点总能提供至少一样宽的矩形。栈中存的是二元组，单个候选比只存下标更耗内存。

### Python 3 · 对照解

```python
class Solution:
    def largestRectangleArea(self, heights):
        best = 0
        stack = [(-1, 0)]
        for i, x in enumerate(heights):
            start = i
            while stack[-1][1] > x:
                start, h = stack.pop()
                area = h * (i - start)
                if area > best:
                    best = area
            if stack[-1][1] < x:
                stack.append((start, x))
        end = len(heights)
        for start, h in stack:
            area = h * (end - start)
            if area > best:
                best = area
        return best
```

## C++ 与 Java 的实现细节

递增栈保存柱子下标。柱子出栈时新栈顶给出左侧更矮位置，当前位置给出右边界，等高柱保留较新的下标。时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int largestRectangleArea(vector<int>& heights) {
        int n = heights.size(), top = 0, best = 0;
        vector<int> pos(n);
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i];
            while (top > 0 && heights[pos[top - 1]] >= h) {
                int x = heights[pos[--top]], l = top == 0 ? -1 : pos[top - 1];
                best = max(best, x * (i - l - 1));
            }
            if (i < n) pos[top++] = i;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int largestRectangleArea(int[] heights) {
        int n = heights.length, top = 0, best = 0;
        int[] pos = new int[n];
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i];
            while (top > 0 && heights[pos[top - 1]] >= h) {
                int x = heights[pos[--top]], l = top == 0 ? -1 : pos[top - 1];
                best = Math.max(best, x * (i - l - 1));
            }
            if (i < n)
                pos[top++] = i;
        }
        return best;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 47 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
