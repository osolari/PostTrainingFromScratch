// macOS browser checks. Link the system WebKit and AppKit frameworks.
// WebView lets a command-line test render a document without opening a window.
#import <WebKit/WebKit.h>
#import <AppKit/AppKit.h>

static NSString *evaluate(WebView *view, NSString *code) {
    return [view stringByEvaluatingJavaScriptFromString:code];
}

static void drainEvents(void) {
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.025]];
}

static BOOL waitFor(WebView *view, NSString *condition, int seconds) {
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:seconds];
    do {
        drainEvents();
        if (view.mainFrameTitle.length && [evaluate(view,condition) isEqual:@"true"]) return YES;
    } while (deadline.timeIntervalSinceNow > 0);
    return NO;
}

static BOOL screenshot(WebView *view, NSString *name, BOOL reader) {
    NSView *doc = view.mainFrame.frameView.documentView;
    // The gallery can run to hundreds of screens. Capture the first viewport.
    NSRect rect = doc.bounds;
    if (reader) rect.size.height = MIN(1100, rect.size.height);
    NSBitmapImageRep *pixels = [doc bitmapImageRepForCachingDisplayInRect:rect];
    [doc cacheDisplayInRect:rect toBitmapImageRep:pixels];
    NSData *png = [pixels representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    return [png writeToFile:name atomically:YES];
}

static BOOL check(NSString *file, NSString *checks, NSString *out, int width, BOOL reader) {
    BOOL live = [file hasPrefix:@"https://"];
    NSURL *url = live ? [NSURL URLWithString:file] : [NSURL fileURLWithPath:file];
    NSString *chapter = live ? [[url.path substringFromIndex:1] stringByReplacingOccurrencesOfString:@"/" withString:@"-"]
                             : url.URLByDeletingLastPathComponent.lastPathComponent;
    NSString *parent = url.URLByDeletingLastPathComponent.URLByDeletingLastPathComponent.lastPathComponent;
    if (!live && reader && [parent hasPrefix:@"ch"])
        chapter = [NSString stringWithFormat:@"%@-%@", parent, chapter];
    NSString *name = [out stringByAppendingPathComponent:
                      [NSString stringWithFormat:@"%@-%d", chapter, width]];
    WebView *view = [[WebView alloc] initWithFrame:NSMakeRect(0, 0, width, 840)
                                        frameName:nil groupName:nil];
    if (live) {
        [view.mainFrame loadRequest:[NSURLRequest requestWithURL:url]];
    } else {
        NSData *html = [NSData dataWithContentsOfURL:url];
        [view.mainFrame loadData:html MIMEType:@"text/html" textEncodingName:@"UTF-8" baseURL:url];
    }
    int timeout = live ? 18 : 4;
    if (!waitFor(view, @"document.readyState==='complete' && !!document.querySelector('main h1')", timeout)
        || (live && ![view.mainFrameURL isEqual:file])) {
        NSLog(@"Could not open %@", file);
        [view close];
        return NO;
    }
    BOOL ok = YES;
    if (reader) {
        // Zoom tests need the first image decoded, including a lazy gallery thumbnail.
        evaluate(view, @"const firstPlate=document.querySelector('.paper img,.plate img');"
                       "if(firstPlate) firstPlate.loading='eager';");
        ok = waitFor(view, @"document.fonts.status==='loaded' && Array.from(document.images).every("
                            "im=>im.id==='full' || (im!==firstPlate && im.getBoundingClientRect().top>=innerHeight) || "
                            "(im.complete && im.naturalWidth>0))", timeout);
        if (!ok) NSLog(@"Fonts or visible images did not load on %@", file);
    }
    if (width == 390 || width == 1280) {
        ok &= screenshot(view, [name stringByAppendingString:@".png"], reader);
    }
    if (reader) {
        evaluate(view, @"document.getElementById('find').click()");
        // Opening the dialog can trigger a new font download for its heading.
        ok &= waitFor(view, @"!!window.bookIndex && document.fonts.status==='loaded'", timeout);
    }
    NSString *result = evaluate(view,checks);
    if (![result hasPrefix:@"{"] ||
        ![result writeToFile:[name stringByAppendingString:@".json"]
                 atomically:YES encoding:NSUTF8StringEncoding error:NULL]) {
        NSLog(@"Failed to run tests on %@ at %d", file, width);
        ok = NO;
    }
    drainEvents();
    if (width == 320 || width == 768) {
        ok &= screenshot(view, [name stringByAppendingString:@"-expanded.png"], reader);
    }
    if (![evaluate(view, @"document.documentElement.dataset.passed") isEqual:@"true"]) {
        NSLog(@"See %@.json for failed checks", name);
        ok = NO;
    }
    [view close];
    return ok;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 4) {
            fprintf(stderr, "Usage: webkit OUTPUT_DIR CHECKS.js [--single] PAGE.html|HTTPS_URL ...\n");
            return 2;
        }
        NSString *out = @(argv[1]);
        NSString *checks = [NSString stringWithContentsOfFile:@(argv[2])
                                      encoding:NSUTF8StringEncoding error:NULL];
        if (!checks || ![[NSFileManager defaultManager] createDirectoryAtPath:out
                         withIntermediateDirectories:YES attributes:nil error:NULL]) return 2;
        BOOL reader = [@(argv[2]).lastPathComponent isEqual:@"reader.js"];
        // Batches may run concurrently. Keep their response caches in memory.
        [NSURLCache setSharedURLCache:[[NSURLCache alloc] initWithMemoryCapacity:48*1024*1024
                                                                    diskCapacity:0 diskPath:nil]];
        int failures = 0;
        BOOL single = [@(argv[3]) isEqual:@"--single"];
        int widths[] = {1024, 1280, 390, 320, 360, 768};
        int count = single ? 1 : sizeof(widths)/sizeof(widths[0]);
        int first = single ? 4 : 3;
        if (argc<=first) return 2;
        for (int i=first; i<argc; i++) {
            for (int k=0; k<count; k++) {
                @autoreleasepool {
                    if (!check(@(argv[i]),checks,out,widths[k],reader)) failures++;
                }
            }
        }
        printf("%d documents, %d widths, %d failed runs\n", argc - first, count, failures);
        return failures ? 1 : 0;
    }
}
