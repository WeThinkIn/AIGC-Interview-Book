# 302. 包含全部黑色像素的最小矩形

困难 · 算法 · [原题](https://leetcode.cn/problems/smallest-rectangle-enclosing-black-pixels/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../301/README.md) · [下一题](../303/README.md)

已知一片连通黑色像素中的一个点，求包住全部黑色像素的最小轴对齐矩形面积。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0302.Smallest%20Rectangle%20Enclosing%20Black%20Pixels/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 利用黑色投影连续性二分四条边

以已知黑点为界，分别向上下二分存在黑点的行范围。只在这个行范围内检查列，再二分左右边界。

### 为什么成立

水平或垂直相连使黑点在行轴与列轴上的投影都是连续区间。以内部点分隔后每侧的是否含黑点都是单调条件，可以用二分精确定位。

时间复杂度为 `O(n log(m+1)+m log(n+1))`，辅助空间为 `O(1)`。

### 边界条件

下边和右边采用开区间。如果最外一行或一列仍有黑点，边界就取矩阵大小。

### Python 3

```python
class Solution:
    def minArea(self, image, x, y):
        m, n = len(image), len(image[0])

        def boundary(lo, hi, test):
            while lo < hi:
                mid = (lo + hi) // 2
                if test(mid):
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        top = boundary(0, x, lambda i: "1" in image[i])
        down = boundary(x + 1, m, lambda i: "1" not in image[i])

        def black(j):
            return any(image[i][j] == "1" for i in range(top, down))

        left = boundary(0, y, black)
        right = boundary(y + 1, n, lambda j: not black(j))
        return (down - top) * (right - left)
```

## C++ 与 Java 的实现细节

连通区域在行轴和列轴上的投影各是一段连续区间。以给定黑点为界，分别二分首个有黑点的位置和后方首个没有黑点的位置。时间 O(n log(m+1)+m log(n+1))，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minArea(vector<vector<char>>& image, int x, int y) {
        int m = image.size(), n = image[0].size();
        auto edge = [&](int lo, int hi, int width, bool row, bool first) {
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                bool black = false;
                for (int j = 0; j < width; j++)
                    if ((row ? image[mid][j] : image[j][mid]) == '1') {
                        black = true;
                        break;
                    }
                if (black == first)
                    hi = mid;
                else
                    lo = mid + 1;
            }
            return lo;
        };
        return (edge(x + 1, m, n, true, false) - edge(0, x, n, true, true)) *
               (edge(y + 1, n, m, false, false) - edge(0, y, m, false, true));
    }
};
```

### Java

```java
class Solution {
    private int edge(char[][] image, int lo, int hi, int width, boolean row, boolean first) {
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            boolean black = false;
            for (int j = 0; j < width; j++)
                if ((row ? image[mid][j] : image[j][mid]) == '1') {
                    black = true;
                    break;
                }
            if (black == first)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
    public int minArea(char[][] image, int x, int y) {
        int m = image.length, n = image[0].length;
        return (edge(image, x + 1, m, n, true, false) - edge(image, 0, x, n, true, true))
            * (edge(image, y + 1, n, m, false, false) - edge(image, 0, y, m, false, true));
    }
}
```

## 本地复核

Python 3 通过 120 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
