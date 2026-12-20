# 84. 柱状图中最大的矩形

Hot 100 · 第 73 题 · 栈

困难 · 算法 · [原题](https://leetcode.cn/problems/largest-rectangle-in-histogram/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [Python 3 优化实例](../优化实例.md#change-84) · [上一题](../739/README.md) · [下一题](../215/README.md)

在连续柱形图中选择一段相邻柱子，求能放入的最大矩形面积。

**数据范围与要求**　有 1 到 100,000 根宽度为 1 的柱子，高度为 0 到 10,000。矩形横跨连续的柱子，面积上界为 10⁹。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 1.38 个百分点，内存击败率低 1.17 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764030024/) | 99/99 | 207 ms | 11.77% | 29.8 MB | 95.73% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764031503/) | 99/99 | 68 ms | 99.98% | 29.7 MB | 97.29% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764170833/) | 99/99 | 9 ms | 95.99% | 79.8 MB | 49.90% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764233542/) | 99/99 | 9 ms | 95.94% | 82.8 MB | 41.52% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764170879/) | 99/99 | 7 ms | 98.57% | 72.1 MB | 99.03% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764233592/) | 99/99 | 6 ms | 99.96% | 73.2 MB | 97.85% |

</div>

## 弹栈时计算以当前柱高为下界的宽度

保持严格递增的柱高下标栈，以 −1 作为左哨兵。遇到不高于栈顶的柱子，就弹出并计算从新栈顶后一位到当前下标前一位的矩形。最后额外扫描一个高度零。

### 手推一例

输入为 `heights = [2,1,4,5,1,3]`。

输出 `8`。

扫到第二个高度 1 时，先结算高度 5，宽度为 1。再结算高度 4，它可以同时覆盖 4 和 5 两根柱子，面积为 8。高度 1 虽然覆盖全段，面积仅为 6。

### 为什么成立

弹出时区间内每根柱都至少有被弹出的高度。若当前高度更低，右边界已确定。若相等，则由较新的同高柱继承更远的左边界，后面仍可算出同一高度的最大宽度。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

宽度是 i−stack[-1]−1。末尾的虚拟零用于处理单调递增的输入，不能在下轮把它当成真实数组下标访问。

### 如何选解法

当较矮的柱子出现时，刚弹出的高度已经不能继续向右扩展。栈中可以只存下标，也可连同每个高度能延伸到的最左位置一起保存。相同高度要按同一套规则处理，尤其不能在覆盖旧柱子时丢掉它能达到的左边界。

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

### C++ · 基础解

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

## C++ · 把矩形可达的最左位置随高度一起入栈

栈中高度严格递增，另存每个高度能延伸到的最左位置。遇到更矮的柱子就结算所有更高的矩形，并继承它们的最左边界。同高柱只留最早的一项，避免重复进出栈。每根柱子最多进出栈一次，时间 O(n)，辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    int largestRectangleArea(vector<int>& heights) {
        int n = heights.size();
        vector<int> first(n), value(n);
        int top = 0, answer = 0;
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i], start = i;
            while (top > 0 && value[top - 1] > h) {
                --top;
                start = first[top];
                int area = value[top] * (i - start);
                if (area > answer) answer = area;
            }
            if (h > 0 && (top == 0 || value[top - 1] < h)) {
                value[top] = h;
                first[top++] = start;
            }
        }
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 把矩形可达的最左位置随高度一起入栈

栈中高度严格递增，另存每个高度能延伸到的最左位置。遇到更矮的柱子就结算所有更高的矩形，并继承它们的最左边界。同高柱只留最早的一项，避免重复进出栈。每根柱子最多进出栈一次，时间 O(n)，辅助空间 O(n)。

### Java · 对照解

```java
class Solution {
    public int largestRectangleArea(int[] heights) {
        int n = heights.length;
        int[] first = new int[n], value = new int[n];
        int top = 0, answer = 0;
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i], start = i;
            while (top > 0 && value[top - 1] > h) {
                --top;
                start = first[top];
                int area = value[top] * (i - start);
                if (area > answer) answer = area;
            }
            if (h > 0 && (top == 0 || value[top - 1] < h)) {
                value[top] = h;
                first[top++] = start;
            }
        }
        return answer;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 47 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 84` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
