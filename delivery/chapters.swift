// macOS renderer for the topic-based report. Each run lays out text twice to resolve page numbers.
import AppKit
import PDFKit

let args = CommandLine.arguments
let data = try Data(contentsOf:URL(fileURLWithPath:args[1]))
let items = try JSONSerialization.jsonObject(with:data) as! [[Any]]
let url = URL(fileURLWithPath:args[2])
var box = CGRect(x:0,y:0,width:595,height:842)
let x:CGFloat = 85, w:CGFloat = 464
var pages = [Int:Int]()
func text(_ s:String,_ size:CGFloat=14,_ bold:Bool=false,_ align:NSTextAlignment = .justified) -> NSAttributedString {
    let p=NSMutableParagraphStyle()
    p.alignment=align
    p.lineHeightMultiple=size>=14 ? 1.33 : 1.12
    if align == .justified && size>=14 { p.firstLineHeadIndent=35 }
    let f=NSFont(name:bold ? "TimesNewRomanPS-BoldMT":"TimesNewRomanPSMT",size:size)!
    return NSAttributedString(string:s,attributes:[.font:f,.paragraphStyle:p,.foregroundColor:NSColor.black])
}
let opts:NSString.DrawingOptions=[.usesLineFragmentOrigin,.usesFontLeading]
func ht(_ s:NSAttributedString,_ width:CGFloat=w) -> CGFloat {
    ceil(s.boundingRect(with:CGSize(width:width,height:10000),options:opts).height)+2
}
func put(_ s:NSAttributedString,_ top:CGFloat,_ left:CGFloat=x,_ width:CGFloat=w) {
    s.draw(with:CGRect(x:left,y:top,width:width,height:ht(s,width)+1),options:opts)
}
func render(_ target:URL) {
    let c=CGContext(target as CFURL,mediaBox:&box,nil)!
    var page=0, y:CGFloat=0
    func start() {
        if page>0 { c.endPDFPage() }
        page+=1
        c.beginPDFPage(nil)
        c.translateBy(x:0,y:842)
        c.scaleBy(x:1,y:-1)
        NSGraphicsContext.current=NSGraphicsContext(cgContext:c,flipped:true)
        if page>1 { put(text(String(page),12,false,.center),802,0,595) }
        y=56
    }
    func fit(_ height:CGFloat) {
        if y+height>785 && y>57 {start()}
        precondition(y+height<800,"Block too large on page \(page)")
    }
    start()
    for (i,item) in items.enumerated() {
        let kind=item[0] as! String
        let s=item[1] as? String ?? ""
        switch kind {
        case "cover":
            let tops:[CGFloat]=[60,90,178,261,302,370,580,740]
            for (j,a) in (item[1] as! [String]).enumerated() {
                let t=text(a,j==5 ? 17:14,[1,3,5].contains(j),j==6 ? .right:.center)
                put(t,tops[j])
            }
        case "h1":
            start()
            pages[i]=page
            let a=text(s.uppercased(),15,true,.center)
            put(a,y);y+=ht(a)+17
            if s=="Содержание" {
                for (j,row) in items.enumerated() {
                    let k=row[0] as! String
                    if k != "h1" && k != "h2" {continue}
                    let name=row[1] as! String
                    if k=="h2" && name.first?.isNumber != true {continue}
                    if name=="Содержание" {continue}
                    let indent:CGFloat=k=="h2" ? 14:0
                    let a=text(name,12,k=="h1",.left)
                    let h=ht(a,w-indent-30)+1
                    fit(h);put(a,y,x+indent,w-indent-30)
                    put(text(String(pages[j] ?? 0),12,false,.right),y,x+w-30,30);y+=h
                }
            }
        case "caption","h2":
            let a=text(s,kind=="h2" ? 14:12,kind=="h2",.left)
            let h=ht(a)+14
            var extra:CGFloat=65
            if let next=items[i+1][1] as? String {extra=ht(text(next))+6}
            if let rows=items[i+1][1] as? [[String]] {extra=rows.count>6 ? 285:185}
            fit(h+extra);pages[i]=page;put(a,y+6);y+=h
        case "pic":
            let pair=item[1] as! [String]
            let im=NSImage(contentsOfFile:pair[0])!
            let width=min(w,440*im.size.width/im.size.height)
            let h=width*im.size.height/im.size.width
            let a=text(pair[1],12,false,.center)
            fit(h+ht(a)+20)
            im.draw(in:CGRect(x:x+(w-width)/2,y:y+3,width:width,height:h),from:.zero,operation:.copy,fraction:1,respectFlipped:true,hints:nil)
            put(a,y+h+7);y+=h+ht(a)+20
        case "table":
            let rows=item[1] as! [[String]]
            let n=rows[0].count
            let fractions:[CGFloat] = n==5 && rows[0][0]=="Дата" ? [0.14,0.16,0.22,0.25,0.23] : n==4 && rows[0][1].contains("Среднее") ? [0.24,0.25,0.15,0.36] : Array(repeating:1/CGFloat(n),count:n)
            func row(_ fields:[String],_ header:Bool,_ paint:Bool)->CGFloat {
                var off=x
                let texts=fields.map{text($0,n>=5 ? 10:11,header,.left)}
                let h=(texts.indices.map{ht(texts[$0],w*fractions[$0]-8)}.max() ?? 0)+7
                if paint {
                    for j in texts.indices {
                        let width=w*fractions[j]
                        let r=CGRect(x:off,y:y,width:width,height:h)
                        if header { c.setFillColor(gray:0.91,alpha:1);c.fill(r) }
                        c.setStrokeColor(gray:0.4,alpha:1);c.stroke(r,width:0.5)
                        put(texts[j],y+3,off+4,width-8);off+=width
                    }
                }
                return h
            }
            for (j,r) in rows.enumerated() {
                if y+row(r,j==0,false)>785 {
                    start()
                    if j>0 {y+=row(rows[0],true,true)}
                }
                y+=row(r,j==0,true)
            }
            y+=10
        default:
            let a=text(s,s.contains("URL:") || s.contains(" // ") || s.contains("ГОСТ ") ? 12:14)
            let h=ht(a)+4
            fit(h);put(a,y);y+=h
        }
    }
    c.endPDFPage()
    c.closePDF()
    NSGraphicsContext.current=nil
}
let tmp=URL(fileURLWithPath:args[1]+".pdf")
render(tmp);render(url)
try? FileManager.default.removeItem(at:tmp)
let pdf=PDFDocument(url:url)!
let toc=pdf.page(at:2)!.string!
precondition(!toc.contains(" 0\n"))
for (idx,num) in pages {
    let title=items[idx][1] as! String
    if title=="Содержание" {continue}
    let normalized = { (s:String) in s.lowercased().filter{$0.isLetter || $0.isNumber} }
    precondition(normalized(pdf.page(at:num-1)!.string!).contains(normalized(title)),title)
}
print(pdf.pageCount)
for i in 0..<pdf.pageCount {
    let p=pdf.page(at:i)!
    print(i+1,(p.string ?? "").prefix(35))
    if args.count<4 {continue}
    let small=p.thumbnail(of:CGSize(width:160,height:225),for:.mediaBox)
    try small.tiffRepresentation!.write(to:URL(fileURLWithPath:args[1]+String(i)+".tiff"))
}
